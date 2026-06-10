"""Validation checks.

- Bridge-free guarantee: every hole on every sheet is connected with no
  detached interior islands (fill_holes is a no-op on each component).
- Paint-order correctness: recompose the sheets in scheduled order in
  software; the result must match the snapped input (modulo dropped tiny
  holes and min-feature edits, which are reported as a deviation fraction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .holes import Sheet
from .levelmap import CROSS4
from .palette import SnapResult


@dataclass
class VerifyResult:
    bridge_free: bool
    bridge_violations: int
    composite: np.ndarray            # (H, W, 3) simulated painted result
    mismatch_frac: float
    mismatch_mask: np.ndarray


def simulate(sheets: list[Sheet], snap: SnapResult) -> np.ndarray:
    canvas = np.empty((*snap.index_map.shape, 3), dtype=np.uint8)
    canvas[...] = snap.background
    for sheet in sheets:
        canvas[sheet.mask] = sheet.color
    return canvas


def verify(sheets: list[Sheet], snap: SnapResult) -> VerifyResult:
    violations = 0
    for sheet in sheets:
        filled = ndimage.binary_fill_holes(sheet.mask, structure=CROSS4)
        if (filled & ~sheet.mask).any():
            violations += 1

    composite = simulate(sheets, snap)
    target = snap.snapped_rgb
    mismatch = (composite != target).any(axis=2)
    return VerifyResult(
        bridge_free=(violations == 0),
        bridge_violations=violations,
        composite=composite,
        mismatch_frac=float(mismatch.mean()),
        mismatch_mask=mismatch,
    )
