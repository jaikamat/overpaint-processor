"""Hole simplification: contours that will be painted over later anyway can
be changed freely without affecting the final image.

A pixel is "hole-able" on sheet k if some LATER sheet cuts a hole there but
sheet k does not — painting it now with sheet k's color is invisible in the
end result. The paper's 3x3 majority filter merges a hole-able pixel into
the hole when >=4 of its 8 neighbors are hole pixels, snapping boundaries
onto straight lines in the 8 cardinal/ordinal directions.

After simplification every hole must remain solid (bridge-free guarantee:
no enclosed plate pockets, which would be detached islands). Pockets that
are entirely hole-able are absorbed; otherwise the offending added pixels
are peeled back.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .holes import Sheet
from .levelmap import CROSS4

NEIGH8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


def simplify_sheets(sheets: list[Sheet], iterations: int) -> list[str]:
    """Mutates sheet.mask in place. Returns report lines."""
    report = []
    if iterations <= 0:
        return report
    n = len(sheets)
    # laters[k] = union of masks of sheets k+1..n-1; build by walking backwards.
    laters = [None] * n
    acc = np.zeros(sheets[0].mask.shape, dtype=bool)
    for k in range(n - 1, -1, -1):
        laters[k] = acc.copy()
        acc |= sheets[k].mask

    for k, sheet in enumerate(sheets):
        original = sheet.mask.copy()
        holeable = laters[k] & ~sheet.mask
        added_total = 0
        for _ in range(iterations):
            count = ndimage.convolve(sheet.mask.astype(np.uint8), NEIGH8,
                                     mode="constant", cval=0)
            add = holeable & ~sheet.mask & (count >= 4)
            if not add.any():
                break
            sheet.mask |= add
            holeable &= ~sheet.mask
            added_total += int(add.sum())
        fixed = ensure_solid(sheet.mask, original, laters[k])
        if added_total or fixed:
            report.append(
                f"sheet {k + 1} ({sheet.hex}): simplification merged {added_total} px"
                + (f", pocket guard adjusted {fixed} px" if fixed else "")
            )
    return report


def ensure_solid(mask: np.ndarray, original: np.ndarray, holeable_base: np.ndarray,
                 max_iter: int = 50) -> int:
    """Make every connected component of `mask` solid without changing the
    final composite. Pockets covered by later sheets are absorbed into the
    hole; otherwise pixels added beyond `original` are peeled back around the
    pocket until it opens. Mutates mask; returns number of pixels changed."""
    changed = 0
    for _ in range(max_iter):
        filled = ndimage.binary_fill_holes(mask, structure=CROSS4)
        pockets = filled & ~mask
        if not pockets.any():
            return changed
        absorbable = pockets & holeable_base
        if absorbable.any():
            mask |= absorbable
            changed += int(absorbable.sum())
            pockets &= ~absorbable
        if not pockets.any():
            continue
        ring = ndimage.binary_dilation(pockets, structure=np.ones((3, 3), bool))
        peel = ring & mask & ~original
        if not peel.any():
            # Pocket bounded by original hole pixels: absorb as last resort
            # (the plate island would fall out physically anyway).
            mask |= pockets
            changed += int(pockets.sum())
            continue
        mask &= ~peel
        changed += int(peel.sum())
    return changed
