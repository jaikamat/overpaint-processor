"""Image loading, palette detection, and deterministic palette snapping.

Replaces the paper's K-means color decomposition: the input art already has
a limited palette, so every pixel is mapped to its nearest palette color.
Anti-aliased edge pixels and JPEG ringing collapse onto the palette; a
despeckle pass sweeps up residual misclassified pixels before region
labeling (the level map is sensitive to speckle noise).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage

CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def parse_hex(s: str) -> tuple[int, int, int]:
    s = s.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"bad hex color: {s!r}")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(c) for c in rgb))


@dataclass
class SnapResult:
    index_map: np.ndarray          # (H, W) int: index into colors, or -1 = background
    colors: list[tuple[int, int, int]]   # paintable palette colors
    background: tuple[int, int, int]
    out_of_tolerance_frac: float
    despeckled_px: int

    @property
    def snapped_rgb(self) -> np.ndarray:
        """Reconstruct the snapped image (background where index == -1)."""
        h, w = self.index_map.shape
        lut = np.array([self.background] + list(self.colors), dtype=np.uint8)
        return lut[self.index_map + 1]


def load_rgb(path: str, background: tuple[int, int, int] | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an image as (H, W, 3) uint8. Returns (rgb, transparent_mask).

    Warns loudly on JPEG: lossy compression shatters flat fills into
    near-color noise, which fragments the region/level-map stages.
    """
    img = Image.open(path)
    if (img.format or "").upper() in ("JPEG", "JPG"):
        warnings.warn(
            "Input is JPEG. Lossy compression sprays near-color noise around "
            "edges and can corrupt region labeling. Re-export as PNG if at all "
            "possible; otherwise rely on --snap-tolerance/--despeckle and "
            "inspect the debug output carefully.",
            stacklevel=2,
        )
    img = img.convert("RGBA")
    arr = np.asarray(img)
    rgb = arr[..., :3].copy()
    alpha = arr[..., 3]
    transparent = alpha < 128
    if transparent.any():
        fill = background if background is not None else (255, 255, 255)
        rgb[transparent] = fill
        return rgb, transparent
    return rgb, None


def detect_background(rgb: np.ndarray, transparent: np.ndarray | None) -> tuple[int, int, int]:
    """Background = transparency fill if present, else most common border color."""
    if transparent is not None and transparent.any():
        ys, xs = np.nonzero(transparent)
        return tuple(int(c) for c in rgb[ys[0], xs[0]])
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    colors, counts = np.unique(border.reshape(-1, 3), axis=0, return_counts=True)
    return tuple(int(c) for c in colors[np.argmax(counts)])


def detect_palette(
    rgb: np.ndarray,
    snap_tolerance: float,
    max_colors: int = 16,
    min_frac: float = 0.005,
) -> list[tuple[int, int, int]]:
    """Auto-detect the discrete palette: greedy frequency-ranked peak picking.

    Accept colors in descending pixel-count order, skipping any candidate
    within ~2x snap tolerance of an already-accepted color (those are
    anti-aliasing/compression satellites of a real palette color).
    """
    flat = rgb.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    total = flat.shape[0]
    sep = max(2.0 * snap_tolerance, 24.0)
    accepted: list[np.ndarray] = []
    for i in order:
        c = colors[i].astype(float)
        if counts[i] < min_frac * total and accepted:
            break
        if all(np.linalg.norm(c - a) > sep for a in accepted):
            accepted.append(c)
        if len(accepted) >= max_colors:
            break
    if not accepted:
        raise ValueError("could not detect any palette colors")
    return [tuple(int(v) for v in a) for a in accepted]


def snap(
    rgb: np.ndarray,
    palette: list[tuple[int, int, int]],
    background: tuple[int, int, int],
    snap_tolerance: float = 12.0,
    despeckle_px: int = 9,
    transparent: np.ndarray | None = None,
) -> SnapResult:
    """Map every pixel to its nearest palette-or-background color.

    Index -1 means background; 0..K-1 index `colors` (palette minus the
    background color if it appears in the palette).
    """
    colors = [c for c in palette if tuple(c) != tuple(background)]
    entries = [tuple(background)] + colors  # entry 0 = background

    h, w = rgb.shape[:2]
    px = rgb.astype(np.int32)
    best_d = np.full((h, w), np.iinfo(np.int32).max, dtype=np.int64)
    best_i = np.zeros((h, w), dtype=np.int16)
    for i, c in enumerate(entries):
        d = ((px - np.array(c, dtype=np.int32)) ** 2).sum(axis=2)
        better = d < best_d
        best_d[better] = d[better]
        best_i[better] = i

    out_of_tol = float((best_d > snap_tolerance**2).mean())
    index_map = best_i.astype(np.int32) - 1  # -1 = background

    if transparent is not None:
        index_map[transparent] = -1

    removed = _despeckle(index_map, len(colors), despeckle_px)

    return SnapResult(
        index_map=index_map,
        colors=colors,
        background=tuple(background),
        out_of_tolerance_frac=out_of_tol,
        despeckled_px=removed,
    )


def _despeckle(index_map: np.ndarray, n_colors: int, min_px: int) -> int:
    """Reassign connected components smaller than min_px to the dominant
    surrounding color. Sweeps up JPEG ringing / stray anti-aliasing pixels."""
    if min_px <= 1:
        return 0
    removed = 0
    for idx in range(-1, n_colors):
        mask = index_map == idx
        labels, n = ndimage.label(mask, structure=CROSS4)
        if n == 0:
            continue
        sizes = ndimage.sum_labels(np.ones_like(labels), labels, np.arange(1, n + 1))
        small = np.nonzero(sizes < min_px)[0] + 1
        if small.size == 0:
            continue
        objs = ndimage.find_objects(labels)
        for lab in small:
            sl = objs[lab - 1]
            sl = tuple(
                slice(max(s.start - 1, 0), min(s.stop + 1, dim))
                for s, dim in zip(sl, index_map.shape)
            )
            comp = labels[sl] == lab
            ring = ndimage.binary_dilation(comp, structure=CROSS4) & ~comp
            neigh = index_map[sl][ring]
            if neigh.size == 0:
                continue
            vals, counts = np.unique(neigh, return_counts=True)
            index_map[sl][comp] = vals[np.argmax(counts)]
            removed += int(comp.sum())
    return removed
