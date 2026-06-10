"""Bridge-free hole construction (paper eq. 2) and paint scheduling.

For each foreground (odd-level) region A in a color layer, the hole to cut
is A union everything nested inside it — i.e. A with its interior holes
filled. Every hole is therefore one connected solid blob: nothing detaches,
no bridges. The wrong colors inside it are corrected by later sheets.

Scheduling: a hole nested inside another must be painted after it (so its
pigment is not buried). Containment over filled holes is a forest (filled
regions are either nested or disjoint), so a greedy scheduler walks rounds
of the user color order, emitting one sheet per color per round containing
every hole whose ancestors are all already painted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .levelmap import CROSS4, LevelMap, build_level_map
from .palette import SnapResult, to_hex


@dataclass
class Hole:
    id: int
    color_index: int                  # index into SnapResult.colors, or -1 = background color
    mask: np.ndarray                  # bool, cropped to bbox; always solid (no interior holes)
    bbox: tuple[slice, slice]
    area: int
    level: int                        # level of the source region in its layer's tree
    parent: int | None = None         # containment forest over filled holes (across colors)
    note: str = ""

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        out = np.zeros(shape, dtype=bool)
        out[self.bbox] = self.mask
        return out

    def contains_point(self, r: int, c: int) -> bool:
        rs, cs = self.bbox
        if not (rs.start <= r < rs.stop and cs.start <= c < cs.stop):
            return False
        return bool(self.mask[r - rs.start, c - cs.start])


@dataclass
class Sheet:
    index: int                        # paint order, 0-based
    color_index: int
    color: tuple[int, int, int]
    holes: list[Hole]
    mask: np.ndarray                  # bool (H, W): union of hole masks (mutated by later stages)

    @property
    def hex(self) -> str:
        return to_hex(self.color)


def color_layers(snap: SnapResult) -> dict[int, np.ndarray]:
    """Binary layer per paintable color, border forced to background."""
    layers = {}
    for i in range(len(snap.colors)):
        layer = snap.index_map == i
        layer[0, :] = layer[-1, :] = layer[:, 0] = layer[:, -1] = False
        layers[i] = layer
    return layers


def build_holes(
    snap: SnapResult,
    min_hole_area_frac: float = 0.0001,
    paint_background: str = "auto",   # auto | never | always
) -> tuple[list[Hole], dict[int, LevelMap], list[str]]:
    """All holes across all color layers, plus level maps and warnings."""
    h, w = snap.index_map.shape
    total = h * w
    min_area = max(1, int(round(min_hole_area_frac * total)))

    holes: list[Hole] = []
    level_maps: dict[int, LevelMap] = {}
    warnings_: list[str] = []
    dropped = 0
    hid = 0

    for ci, layer in color_layers(snap).items():
        lm = build_level_map(layer)
        level_maps[ci] = lm
        for rid, reg in lm.regions.items():
            if not reg.is_fg:
                continue
            region_mask = lm.region_id[reg.bbox] == rid
            filled = ndimage.binary_fill_holes(region_mask, structure=CROSS4)
            area = int(filled.sum())
            if area < min_area:
                dropped += 1
                continue
            holes.append(Hole(id=hid, color_index=ci, mask=filled, bbox=reg.bbox,
                              area=area, level=reg.level))
            hid += 1

    # Enclosed background regions: true-background areas not connected to the
    # border get painted over by some enclosing hole, so they need a sheet of
    # background-matching paint to restore them.
    if paint_background != "never":
        bg = snap.index_map == -1
        labels, n = ndimage.label(bg, structure=CROSS4)
        border_labels = set(np.unique(np.concatenate(
            [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
        objs = ndimage.find_objects(labels)
        n_bg_holes = 0
        for lab in range(1, n + 1):
            if lab in border_labels:
                continue
            sl = objs[lab - 1]
            region_mask = labels[sl] == lab
            filled = ndimage.binary_fill_holes(region_mask, structure=CROSS4)
            area = int(filled.sum())
            if area < min_area:
                dropped += 1
                continue
            holes.append(Hole(id=hid, color_index=-1, mask=filled, bbox=sl,
                              area=area, level=0, note="enclosed background"))
            hid += 1
            n_bg_holes += 1
        if n_bg_holes and paint_background == "auto":
            warnings_.append(
                f"{n_bg_holes} enclosed background region(s) found: these sit inside "
                f"painted areas and will be restored with background-colored paint "
                f"({to_hex(snap.background)}). You will need pigment matching the "
                f"substrate, or pass --paint-background never to leave them painted over."
            )

    if dropped:
        warnings_.append(f"dropped {dropped} hole(s) below min area ({min_area} px).")

    _build_containment_forest(holes)
    return holes, level_maps, warnings_


def _build_containment_forest(holes: list[Hole]) -> None:
    """Parent = smallest strictly-larger hole containing a representative pixel.

    Filled holes are pairwise nested or disjoint, so one interior point
    decides containment.
    """
    for h2 in holes:
        rs, cs = h2.bbox
        rr, cc = np.nonzero(h2.mask)
        rep = (rs.start + int(rr[0]), cs.start + int(cc[0]))
        best = None
        for h1 in holes:
            if h1 is h2 or h1.area <= h2.area:
                continue
            if h1.contains_point(*rep):
                if best is None or h1.area < best.area:
                    best = h1
        h2.parent = best.id if best is not None else None


def schedule(
    holes: list[Hole],
    snap: SnapResult,
    color_order: list[int],           # color indices in paint order; may include -1 (background)
) -> list[Sheet]:
    """Greedy: rounds of the user color order; each round emits one sheet per
    color holding every hole of that color whose ancestors are painted."""
    shape = snap.index_map.shape
    by_id = {h.id: h for h in holes}
    painted: set[int] = set()
    remaining = {h.id for h in holes}
    sheets: list[Sheet] = []

    used_colors = {h.color_index for h in holes}
    order = [c for c in color_order if c in used_colors]
    order += sorted(used_colors - set(order))   # colors the user omitted go last

    while remaining:
        progressed = False
        for ci in order:
            ready = [
                by_id[hid] for hid in sorted(remaining)
                if by_id[hid].color_index == ci
                and (by_id[hid].parent is None or by_id[hid].parent in painted)
            ]
            if not ready:
                continue
            color = snap.background if ci == -1 else snap.colors[ci]
            mask = np.zeros(shape, dtype=bool)
            for hole in ready:
                mask[hole.bbox] |= hole.mask
            sheets.append(Sheet(index=len(sheets), color_index=ci, color=tuple(color),
                                holes=ready, mask=mask))
            for hole in ready:
                painted.add(hole.id)
                remaining.discard(hole.id)
            progressed = True
        if not progressed:
            raise AssertionError("scheduler stalled: containment forest has a cycle?")
    return sheets


def default_color_order(snap: SnapResult) -> list[int]:
    """Light-to-dark by luminance (background-color sheets scheduled by
    luminance too, if any exist)."""
    def luma(c):
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    idxs = list(range(len(snap.colors))) + [-1]
    return sorted(idxs, key=lambda i: -luma(snap.background if i == -1 else snap.colors[i]))
