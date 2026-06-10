"""End-to-end checks: bridge-free guarantee, eq.(2) hole construction,
scheduling constraints, and paint-order recomposition."""

import numpy as np
from scipy import ndimage

from overpaint.holes import build_holes, default_color_order, schedule
from overpaint.levelmap import CROSS4
from overpaint.palette import SnapResult
from overpaint.simplify import simplify_sheets
from overpaint.verify import simulate, verify

WHITE, ORANGE, BLACK = (255, 255, 255), (232, 115, 44), (26, 26, 26)


def snap_from_index(index_map, colors, background=(200, 200, 200)):
    return SnapResult(index_map=index_map.astype(np.int32), colors=list(colors),
                      background=background, out_of_tolerance_frac=0.0,
                      despeckled_px=0)


def disc_idx(arr, cy, cx, r, value):
    y, x = np.ogrid[: arr.shape[0], : arr.shape[1]]
    arr[(y - cy) ** 2 + (x - cx) ** 2 <= r * r] = value
    return arr


def make_donut_image():
    """Orange donut with a white center on background, plus a black dot
    in the white center: three nesting levels across colors."""
    idx = np.full((96, 96), 0, dtype=np.int32)        # 0 = white field
    disc_idx(idx, 48, 48, 30, 1)                       # orange disc
    disc_idx(idx, 48, 48, 16, 0)                       # white center
    disc_idx(idx, 48, 48, 6, 2)                        # black dot
    idx[0, :] = idx[-1, :] = idx[:, 0] = idx[:, -1] = -1   # bg frame
    # make everything not explicitly bg sit on bg: white field IS color 0 here
    return snap_from_index(idx, [WHITE, ORANGE, BLACK])


def test_holes_are_solid_unions():
    snap = make_donut_image()
    holes, _, _ = build_holes(snap, min_hole_area_frac=0.0)
    orange = [h for h in holes if h.color_index == 1]
    assert len(orange) == 1
    # eq.(2): the orange hole is the full solid disc (ring + everything inside)
    full = orange[0].full_mask(snap.index_map.shape)
    filled = ndimage.binary_fill_holes(full, structure=CROSS4)
    assert (full == filled).all()
    assert full.sum() >= (snap.index_map == 1).sum() + (snap.index_map == 2).sum()


def test_schedule_respects_containment():
    snap = make_donut_image()
    holes, _, _ = build_holes(snap, min_hole_area_frac=0.0)
    sheets = schedule(holes, snap, default_color_order(snap))
    painted = set()
    by_id = {h.id: h for h in holes}
    for sheet in sheets:
        for hole in sheet.holes:
            assert hole.parent is None or hole.parent in painted, \
                "hole painted before its enclosing hole"
        for hole in sheet.holes:
            painted.add(hole.id)
    assert painted == set(by_id)


def test_recomposition_matches_input():
    snap = make_donut_image()
    holes, _, _ = build_holes(snap, min_hole_area_frac=0.0)
    sheets = schedule(holes, snap, default_color_order(snap))
    composite = simulate(sheets, snap)
    assert (composite == snap.snapped_rgb).all()


def test_recomposition_after_simplification():
    snap = make_donut_image()
    holes, _, _ = build_holes(snap, min_hole_area_frac=0.0)
    sheets = schedule(holes, snap, default_color_order(snap))
    simplify_sheets(sheets, iterations=5)
    vr = verify(sheets, snap)
    assert vr.bridge_free
    assert vr.mismatch_frac == 0.0, "simplification must not change the final image"


def test_enclosed_background_gets_restored():
    """A ring of color around true background must trigger a bg-restore hole."""
    idx = np.full((64, 64), -1, dtype=np.int32)
    disc_idx(idx, 32, 32, 20, 1)
    disc_idx(idx, 32, 32, 10, -1)          # background showing through center
    snap = snap_from_index(idx, [WHITE, ORANGE, BLACK])
    holes, _, warns = build_holes(snap, min_hole_area_frac=0.0, paint_background="auto")
    bg_holes = [h for h in holes if h.color_index == -1]
    assert len(bg_holes) == 1
    assert any("enclosed background" in w for w in warns)
    sheets = schedule(holes, snap, default_color_order(snap))
    assert (simulate(sheets, snap) == snap.snapped_rgb).all()


def test_two_independent_shapes_share_a_sheet():
    idx = np.full((64, 64), -1, dtype=np.int32)
    disc_idx(idx, 20, 16, 8, 1)
    disc_idx(idx, 44, 48, 8, 1)
    snap = snap_from_index(idx, [WHITE, ORANGE, BLACK])
    holes, _, _ = build_holes(snap, min_hole_area_frac=0.0)
    sheets = schedule(holes, snap, default_color_order(snap))
    assert len(sheets) == 1 and len(sheets[0].holes) == 2
