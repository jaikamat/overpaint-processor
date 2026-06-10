"""Level-map / enclosure tests on the synthetic cases most likely to expose
containment-tree bugs: disc, donut, concentric rings, separate shapes."""

import numpy as np
import pytest

from overpaint.levelmap import build_level_map


def canvas(h=64, w=64):
    return np.zeros((h, w), dtype=bool)


def disc(arr, cy, cx, r, value=True):
    y, x = np.ogrid[: arr.shape[0], : arr.shape[1]]
    arr[(y - cy) ** 2 + (x - cx) ** 2 <= r * r] = value
    return arr


def levels_of(lm):
    return sorted((r.level, r.is_fg) for r in lm.regions.values())


def test_filled_disc():
    a = disc(canvas(), 32, 32, 12)
    lm = build_level_map(a)
    assert levels_of(lm) == [(0, False), (1, True)]


def test_donut():
    a = disc(canvas(), 32, 32, 16)
    disc(a, 32, 32, 7, value=False)          # island in the middle
    lm = build_level_map(a)
    assert levels_of(lm) == [(0, False), (1, True), (2, False)]
    # the island's parent is the ring, the ring's parent is the root
    island = next(r for r in lm.regions.values() if r.level == 2)
    ring = lm.regions[island.parent]
    assert ring.level == 1 and ring.is_fg
    assert ring.parent == lm.root


def test_concentric_rings():
    a = disc(canvas(96, 96), 48, 48, 36)
    disc(a, 48, 48, 28, value=False)
    disc(a, 48, 48, 20, value=True)
    disc(a, 48, 48, 12, value=False)
    disc(a, 48, 48, 5, value=True)
    lm = build_level_map(a)
    assert levels_of(lm) == [(0, False), (1, True), (2, False),
                             (3, True), (4, False), (5, True)]
    # single chain: each level's parent is the previous level
    by_level = {r.level: r for r in lm.regions.values()}
    for lv in range(1, 6):
        assert by_level[lv].parent == by_level[lv - 1].id


def test_two_separate_shapes():
    a = canvas()
    disc(a, 20, 16, 8)
    disc(a, 44, 48, 8)
    lm = build_level_map(a)
    fgs = [r for r in lm.regions.values() if r.is_fg]
    assert len(fgs) == 2
    assert all(r.level == 1 and r.parent == lm.root for r in fgs)


def test_siblings_inside_one_ring():
    # two islands inside one disc: both level 2, same parent
    a = disc(canvas(), 32, 32, 20)
    disc(a, 32, 24, 4, value=False)
    disc(a, 32, 40, 4, value=False)
    lm = build_level_map(a)
    islands = [r for r in lm.regions.values() if r.level == 2]
    assert len(islands) == 2
    assert islands[0].parent == islands[1].parent


def test_border_must_be_background():
    a = np.ones((8, 8), dtype=bool)
    with pytest.raises(ValueError):
        build_level_map(a)
