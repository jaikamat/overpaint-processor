"""Minimum wall width guarantee on final vector geometry."""

import math

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from overpaint.minwall import enforce_min_wall, _plate, _thin_parts
from overpaint.outputs import PlateSpec

W = 0.45


def spec50() -> PlateSpec:
    return PlateSpec(image_w_mm=50, image_h_mm=50, registration="none")


def residual_area(holes, spec, w=W) -> float:
    return sum(t.area for t in _thin_parts(_plate(unary_union(holes), spec), w))


def test_thin_wall_between_two_holes_is_thickened():
    spec = spec50()
    holes = [box(20, 20, 30, 30), box(30.2, 20, 40, 30)]  # 0.2 mm wall
    assert residual_area(holes, spec) > 0.5
    fixed, lines = enforce_min_wall(holes, spec, W)
    assert residual_area(fixed, spec) < 1e-3
    assert sum(p.area for p in fixed) < sum(p.area for p in holes)
    assert any("thickened" in l for l in lines)
    # the gap between the two holes is now at least the floor
    a, b = sorted(fixed, key=lambda p: p.centroid.x)
    assert a.distance(b) >= W - 1e-6


def test_island_holding_neck_is_thickened_and_plate_stays_connected():
    spec = spec50()
    # Annular hole around a plate disc, with a 0.2 mm plate neck holding it:
    # the classic case where the slicer drops the neck and the disc falls out.
    ring = Point(35, 35).buffer(10).difference(Point(35, 35).buffer(6))
    neck = box(34.9, 35, 35.1, 46)  # plate corridor through the annulus
    holes = [ring.difference(neck)]
    assert residual_area(holes, spec) > 0.5
    fixed, lines = enforce_min_wall(holes, spec, W)
    assert residual_area(fixed, spec) < 1e-3
    plate = _plate(unary_union(fixed), spec)
    assert plate.geom_type == "Polygon"  # disc still attached to the frame
    assert not any(p.interiors for p in fixed)


def test_wide_walls_untouched():
    spec = spec50()
    holes = [box(15, 15, 25, 25), box(30, 15, 40, 25)]  # 5 mm wall
    fixed, lines = enforce_min_wall(holes, spec, W)
    assert lines == []
    assert math.isclose(unary_union(fixed).area, unary_union(holes).area)
    assert unary_union(fixed).equals(unary_union(holes))


def test_zero_floor_is_identity():
    spec = spec50()
    holes = [box(20, 20, 30, 30), box(30.05, 20, 40, 30)]
    fixed, lines = enforce_min_wall(holes, spec, 0.0)
    assert fixed is holes
    assert lines == []
