"""Minimum-feature enforcement for 3D-printed stencil plates.

This deliberately lives in the tool, NOT the slicer. Stencil linework is
holes (paint slots) or thin walls between holes; when either drops below
~one extrusion width the slicer fails silently and destructively (slots get
bridged solid and vanish; walls get dropped and adjacent holes merge). Here
we decide per feature — thicken to the printable floor, drop it, or flag it
— and report every action.

Floor = max(min_feature_mm, nozzle * 1.5) converted to pixels via the
print-width scale. Detection is morphological: parts of a mask that vanish
under opening with a floor-diameter disk are sub-floor features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .holes import Sheet
from .levelmap import CROSS4


@dataclass
class FeatureAction:
    sheet: int
    kind: str        # "slot" | "wall"
    action: str      # "thickened" | "dropped" | "flagged"
    n_regions: int
    area_mm2: float


@dataclass
class MinFeatureReport:
    floor_mm: float
    floor_px: float
    actions: list[FeatureAction] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"minimum feature floor: {self.floor_mm:.2f} mm ({self.floor_px:.1f} px)"]
        for a in self.actions:
            out.append(
                f"  sheet {a.sheet + 1}: {a.action} {a.n_regions} sub-floor "
                f"{a.kind} region(s), {a.area_mm2:.2f} mm^2"
            )
        out.extend(f"  note: {n}" for n in self.notes)
        if len(out) == 1:
            out.append("  no sub-floor features found")
        return out


def disk(radius_px: float) -> np.ndarray:
    r = max(1, int(round(radius_px)))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= r * r


def enforce_min_feature(
    sheets: list[Sheet],
    mm_per_px: float,
    nozzle_mm: float,
    min_feature_mm: float | None,
    policy: str,                       # thicken | drop | flag
) -> MinFeatureReport:
    floor_mm = max(min_feature_mm or 0.0, nozzle_mm * 1.5)
    floor_px = floor_mm / mm_per_px
    report = MinFeatureReport(floor_mm=floor_mm, floor_px=floor_px)

    if floor_px < 2.0:
        report.notes.append(
            "feature floor is below 2 px at this resolution; nothing to enforce "
            "(image resolution comfortably exceeds print resolution)."
        )
        return report

    selem = disk(floor_px / 2.0)
    px_area_mm2 = mm_per_px * mm_per_px

    for k, sheet in enumerate(sheets):
        # --- sub-floor paint slots (thin parts of holes) ---
        opened = ndimage.binary_opening(sheet.mask, structure=selem)
        thin_slots = sheet.mask & ~opened
        if thin_slots.any():
            _, n = ndimage.label(thin_slots, structure=CROSS4)
            area = float(thin_slots.sum()) * px_area_mm2
            if policy == "thicken":
                sheet.mask |= ndimage.binary_dilation(thin_slots, structure=selem)
                report.actions.append(FeatureAction(k, "slot", "thickened", n, area))
            elif policy == "drop":
                sheet.mask &= ~thin_slots
                report.actions.append(FeatureAction(k, "slot", "dropped", n, area))
            else:
                report.actions.append(FeatureAction(k, "slot", "flagged", n, area))

        # --- sub-floor walls (thin plate material between holes) ---
        # Pad so the image border counts as wide plate, not a wall edge.
        pad = selem.shape[0]
        plate = np.pad(~sheet.mask, pad, constant_values=True)
        opened = ndimage.binary_opening(plate, structure=selem)
        thin_walls = (plate & ~opened)[pad:-pad, pad:-pad]
        if thin_walls.any():
            _, n = ndimage.label(thin_walls, structure=CROSS4)
            area = float(thin_walls.sum()) * px_area_mm2
            if policy == "thicken":
                sheet.mask &= ~ndimage.binary_dilation(thin_walls, structure=selem)
                report.actions.append(FeatureAction(k, "wall", "thickened", n, area))
            elif policy == "drop":
                sheet.mask |= thin_walls
                report.actions.append(FeatureAction(k, "wall", "dropped", n, area))
            else:
                report.actions.append(FeatureAction(k, "wall", "flagged", n, area))

        if policy != "flag":
            # Keep the bridge-free invariant: no enclosed plate pockets.
            filled = ndimage.binary_fill_holes(sheet.mask, structure=CROSS4)
            pockets = filled & ~sheet.mask
            if pockets.any():
                sheet.mask |= pockets
                report.notes.append(
                    f"sheet {k + 1}: absorbed {int(pockets.sum())} px of plate that "
                    f"became enclosed (would detach physically)."
                )

    if any(a.action == "flagged" for a in report.actions):
        report.notes.append(
            "flagged features were left unchanged: slots below the floor will "
            "likely print closed; walls below it will likely vanish. Consider a "
            "smaller nozzle, a larger --print-width, or --min-feature-policy thicken."
        )
    if any(a.kind == "slot" for a in report.actions):
        report.notes.append(
            "hairline linework detected near/below the printable floor. Truly "
            "fine lines may need a larger (tiled) print or a non-stencil pass "
            "for the line layer (out of MVP scope)."
        )
    return report


def residual_subfloor_px(sheets: list[Sheet], floor_px: float) -> int:
    """Validation: pixels of sub-floor slots surviving in final geometry."""
    if floor_px < 2.0:
        return 0
    selem = disk(floor_px / 2.0)
    total = 0
    for sheet in sheets:
        opened = ndimage.binary_opening(sheet.mask, structure=selem)
        total += int((sheet.mask & ~opened).sum())
    return total
