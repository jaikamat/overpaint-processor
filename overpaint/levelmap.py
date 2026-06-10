"""Level map construction: nesting tree of connected regions in a binary layer.

Within one color layer (binary: this-color vs everything-else), label all
connected regions of BOTH polarities with 4-connectivity, then build the
nesting tree: the border background frame is the root; a region's parent is
the region that immediately encloses it; level = depth in the tree.

Polarity alternates with depth, so odd levels are foreground ("hole levels",
the palette color we want here) and even levels are background ("island
levels" — the parts that would need bridges in a traditional stencil).

Parent finding uses the topmost-pixel rule: regions adjacent to R are only
its parent and its own children (children are sealed inside R), and the
pixel directly above R's topmost row cannot be inside R — so it belongs to
the parent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class Region:
    id: int                      # >0: foreground label; <0: -background label
    is_fg: bool
    level: int = -1
    parent: int | None = None
    children: list[int] = field(default_factory=list)
    bbox: tuple[slice, slice] | None = None
    area: int = 0


@dataclass
class LevelMap:
    region_id: np.ndarray        # (H, W) int32, signed region ids
    regions: dict[int, Region]
    root: int

    def mask_of(self, rid: int) -> np.ndarray:
        return self.region_id == rid

    @property
    def max_level(self) -> int:
        return max(r.level for r in self.regions.values())

    def level_image(self) -> np.ndarray:
        """(H, W) int array of levels, for debug visualization."""
        out = np.zeros(self.region_id.shape, dtype=np.int32)
        for rid, r in self.regions.items():
            out[self.region_id == rid] = r.level
        return out


def build_level_map(binary: np.ndarray) -> LevelMap:
    """binary: bool (H, W) with border already forced to False (background)."""
    binary = np.ascontiguousarray(binary, dtype=bool)
    if binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any():
        raise ValueError("border pixels must be background before building a level map")

    lbl_fg, _ = ndimage.label(binary, structure=CROSS4)
    lbl_bg, _ = ndimage.label(~binary, structure=CROSS4)
    region_id = np.where(binary, lbl_fg, -lbl_bg).astype(np.int32)

    regions: dict[int, Region] = {}
    for labels, sign, is_fg in ((lbl_fg, 1, True), (lbl_bg, -1, False)):
        n = labels.max()
        if n == 0:
            continue
        objs = ndimage.find_objects(labels)
        areas = ndimage.sum_labels(np.ones(labels.shape, dtype=np.int64), labels, np.arange(1, n + 1))
        for lab in range(1, n + 1):
            regions[sign * lab] = Region(
                id=sign * lab, is_fg=is_fg, bbox=objs[lab - 1], area=int(areas[lab - 1])
            )

    root = int(region_id[0, 0])

    # Parent of each region: the region directly above its topmost(-leftmost) pixel.
    for rid, reg in regions.items():
        if rid == root:
            continue
        rs, cs = reg.bbox
        top_row = rs.start
        row_mask = region_id[top_row, cs] == rid
        col = cs.start + int(np.argmax(row_mask))
        if top_row == 0:
            raise AssertionError("non-root region touches the border")
        parent = int(region_id[top_row - 1, col])
        reg.parent = parent
        regions[parent].children.append(rid)

    # Levels by BFS from the root.
    regions[root].level = 0
    queue = [root]
    while queue:
        rid = queue.pop()
        for ch in regions[rid].children:
            regions[ch].level = regions[rid].level + 1
            queue.append(ch)

    for reg in regions.values():
        if reg.level < 0:
            raise AssertionError(f"region {reg.id} disconnected from nesting tree")
        if reg.is_fg != (reg.level % 2 == 1):
            raise AssertionError(f"region {reg.id}: polarity does not alternate with level")

    return LevelMap(region_id=region_id, regions=regions, root=root)
