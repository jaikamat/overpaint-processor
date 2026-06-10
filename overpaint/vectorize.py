"""Raster hole masks -> shapely polygons in millimeters.

Holes are solid blobs by construction (bridge-free guarantee), so each
connected component yields a single outer contour. Contours are traced with
marching squares at the 0.5 level and simplified with Douglas-Peucker;
the `smoothness` knob maps to a tolerance of smoothness/100 mm.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from skimage import measure


def mask_to_polygons_mm(mask: np.ndarray, mm_per_px: float,
                        smoothness: float = 15.0) -> list[Polygon]:
    """Each polygon in mm, x = col * scale, y = row * scale (y-down, SVG-style)."""
    padded = np.pad(mask, 1, constant_values=False)
    contours = measure.find_contours(padded.astype(float), 0.5)
    tol_mm = smoothness / 100.0
    polys = []
    for c in contours:
        # (row, col) -> (x, y), undo the 1px pad
        pts = np.column_stack([c[:, 1] - 1.0, c[:, 0] - 1.0]) * mm_per_px
        if len(pts) < 4:
            continue
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        poly = poly.simplify(tol_mm, preserve_topology=True)
        if poly.is_empty or poly.area <= 0:
            continue
        polys.append(poly)

    if not polys:
        return []
    # Marching squares on solid blobs yields only exterior rings, but a
    # union pass resolves any overlap/nesting robustly.
    merged = unary_union(polys)
    if merged.geom_type == "Polygon":
        return [merged]
    return [g for g in merged.geoms if g.geom_type == "Polygon"]
