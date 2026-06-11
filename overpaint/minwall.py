"""Minimum wall width guarantee on the final vector geometry.

Paint slots (the art's linework) are never thickened or dropped — fidelity
comes first. But the solid plate *walls* between slots must survive slicing:
below ~one extrusion width slicers drop them silently, merging adjacent
holes and detaching any plate region the wall was holding (islands).

Enforcement runs on the final mm-space polygons, after Douglas-Peucker
smoothing, so the guarantee holds in exactly the geometry written to the
SVG/STL, independent of input image resolution. Detection is a morphological
opening of the plate (negative then positive buffer by floor/2); sub-floor
walls are thickened by shaving the adjacent hole edges.
"""

from __future__ import annotations

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

EPS_AREA = 1e-3  # mm^2; ignore buffer-noise slivers


def _polys(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty]


def _plate(solids, spec) -> Polygon:
    plate = box(0.0, 0.0, spec.plate_w, spec.plate_h).difference(solids)
    pins = spec.pin_polygons()
    if pins:
        plate = plate.difference(unary_union(pins))
    return plate


def _thin_parts(plate, w: float) -> list[Polygon]:
    # Mitred joins so sharp corners survive the opening exactly; round joins
    # would shave every convex corner and flag phantom sub-floor slivers.
    opened = plate.buffer(-w / 2.0, join_style=2, mitre_limit=5.0).buffer(
        w / 2.0, join_style=2, mitre_limit=5.0)
    return [t for t in _polys(plate.difference(opened)) if t.area > EPS_AREA]


def enforce_min_wall(
    holes: list[Polygon],
    spec,                              # PlateSpec
    min_wall_mm: float,
    max_iter: int = 5,
) -> tuple[list[Polygon], list[str]]:
    """Thicken sub-floor plate walls by shaving hole edges. Returns the
    corrected hole polygons and report lines (empty when nothing changed)."""
    if min_wall_mm <= 0 or not holes:
        return holes, []
    w = min_wall_mm
    solids = unary_union(holes)
    lines: list[str] = []
    shaved = 0.0
    fragments = 0

    for _ in range(max_iter):
        thin = _thin_parts(_plate(solids, spec), w)
        if not thin:
            break
        fragments += len(thin)
        before = solids.area
        solids = solids.difference(unary_union(thin).buffer(w / 2.0))
        shaved += before - solids.area

    # Defensive invariant: shaving only removes hole area around plate that
    # is already frame-connected, so no enclosed pocket should ever appear.
    # If one does, fill it (it would fall out physically) and say so.
    pocket = 0.0
    kept = []
    for p in _polys(solids):
        if p.interiors:
            pocket += Polygon(p.exterior).area - p.area
            p = Polygon(p.exterior)
        if p.area > EPS_AREA:
            kept.append(p)
    solids = unary_union(kept)

    if fragments:
        lines.append(
            f"min-wall: thickened {fragments} sub-floor wall fragment(s) to "
            f"{w:.2f} mm, shaved {shaved:.2f} mm^2 of hole edge"
        )
    if pocket > EPS_AREA:
        lines.append(
            f"min-wall: WARNING absorbed {pocket:.2f} mm^2 of enclosed plate "
            f"(would detach physically)"
        )
    residual = _thin_parts(_plate(solids, spec), w)
    if residual:
        lines.append(
            f"min-wall: WARNING {sum(t.area for t in residual):.2f} mm^2 of "
            f"sub-floor wall remains after {max_iter} passes; inspect the SVG"
        )
    return _polys(solids), lines
