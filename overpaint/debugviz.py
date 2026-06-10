"""Debug visualizations for every pipeline stage (cf. paper Figure 2)."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .holes import Sheet
from .levelmap import LevelMap
from .palette import SnapResult, to_hex

# Distinct colors for level-map depth visualization.
LEVEL_COLORS = np.array([
    (40, 40, 40), (230, 80, 60), (70, 160, 230), (250, 200, 60),
    (110, 200, 110), (200, 110, 220), (250, 140, 50), (130, 130, 250),
], dtype=np.uint8)


def _save(arr: np.ndarray, path: str) -> None:
    Image.fromarray(arr).save(path)


def dump_debug(out_dir: str, snap: SnapResult, level_maps: dict[int, LevelMap],
               sheets: list[Sheet], composite: np.ndarray,
               mismatch: np.ndarray) -> None:
    d = os.path.join(out_dir, "debug")
    os.makedirs(d, exist_ok=True)

    _save(snap.snapped_rgb, os.path.join(d, "00_snapped.png"))

    for ci, lm in level_maps.items():
        hexname = to_hex(snap.colors[ci]).lstrip("#")
        layer = (snap.index_map == ci)
        _save((layer * 255).astype(np.uint8),
              os.path.join(d, f"01_layer_{ci}_{hexname}.png"))
        levels = lm.level_image()
        img = LEVEL_COLORS[levels % len(LEVEL_COLORS)]
        _save(img, os.path.join(d, f"02_levels_{ci}_{hexname}.png"))

    for sheet in sheets:
        img = np.empty((*sheet.mask.shape, 3), dtype=np.uint8)
        img[...] = (235, 235, 235)                  # plate
        img[sheet.mask] = sheet.color               # holes, in sheet color
        _save(img, os.path.join(
            d, f"03_sheet_{sheet.index + 1:02d}_{sheet.hex.lstrip('#')}.png"))

    _save(composite, os.path.join(d, "04_composite.png"))
    diff = np.zeros((*mismatch.shape, 3), dtype=np.uint8)
    diff[...] = (255, 255, 255)
    diff[mismatch] = (255, 0, 0)
    _save(diff, os.path.join(d, "05_composite_diff.png"))
