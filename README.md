# overpaint — bridge-free multi-layer stencils for 3D printing

Takes a single limited-palette illustration and produces a set of
**bridge-free, multi-layer stencil plates** (SVG + STL) plus a painting
guide, ready to 3D print flat. Based on Fukushima, Qi, Shen & Igarashi,
*OVERPAINT: Automatic Multi-Layer Stencil Generation without Bridges*,
SIGGRAPH Asia 2022 Technical Communications.

Instead of holding isolated "islands" with thin bridges (which leave visible
artifacts), each island is cut as part of a larger solid hole, painted, and
the wrong-colored parts are **painted over** by later sheets with opaque
pigment. Correct painting *order* replaces physical bridges: every sheet
stays fully connected, nothing falls out, no bridge marks.

**Physical requirements:** opaque pigments, and full drying between layers.

## Install

```sh
python3 -m venv .venv && .venv/bin/pip install -e .
```

## Use

The everyday invocation — palette and color order auto-detected, 200 mm wide
print, walls guaranteed printable on a 0.4 mm nozzle (Prusa defaults):

```sh
.venv/bin/overpaint art.png --print-width 200 --min-wall 0.45 \
  --out ./stencils --debug
```

`--min-wall 0.45` and `--print-width 200` are already the defaults, so the
short form is just `.venv/bin/overpaint art.png --out ./stencils --debug` —
they're spelled out above because they're the two knobs you'll actually
adjust (physical size, and the wall floor for a different nozzle). Check
`report.txt` for what the run decided and `debug/04_composite.png` for a
preview of the painted result.

All the knobs:

```sh
overpaint art.png \
  --palette "#ffffff,#e8732c,#1a1a1a" \      # optional; auto-detected if omitted
  --background "#ffffff" \                    # optional; default: border color
  --color-order "#ffffff,#e8732c,#1a1a1a" \   # paint sequence; default light->dark
  --print-width 200 --plate-thickness 1.0 \
  --min-wall 0.45 \                           # solid-wall floor; 0 disables
  --out ./stencils/ --debug
```

Outputs in `--out`:

- `sheet_NN_<hex>.svg` — one per sheet, real-world mm dimensions, holes as
  closed paths. The canonical intermediate.
- `sheet_NN_<hex>.stl` — extruded plate (outline − holes − registration
  pins), watertight, prints flat with no supports.
- `guide.txt` / `guide.svg` — paint order with color swatches.
- `report.txt` — full log of every decision (palette, scheduling,
  simplification).
- `debug/` (with `--debug`) — snapped input, per-color layers, level maps
  colored by nesting depth, per-sheet hole previews, the software-recomposed
  result, and a diff against the input (cf. paper Fig. 2).

## Input notes

- Use **PNG/TIFF/BMP/lossless WebP**. JPEG triggers a loud warning: lossy
  compression turns flat fills into near-color noise at exactly the stage
  the algorithm is most sensitive to. If you must use JPEG, the snap +
  `--despeckle` cleanup absorbs most of it for well-separated palettes —
  check `debug/00_snapped.png` and the level maps.
- Anti-aliased edges are expected; the palette snap quantizes them hard.
- Every plate carries 4 registration pin holes plus a 5th asymmetric keying
  hole, so the stack only assembles one way. Pin with filament offcuts or
  dowels (`--pin-diameter`, default 4 mm).

## Art fidelity comes first (printability is the slicer's job)

Paint slots — the art's linework — are **never** thickened or dropped.
Tapered brush strokes, hairline tips, and other fine markmaking pass
through at full input resolution; the SVG/STL record the art as drawn. If a
slot is too fine for a given nozzle to leave open, that's visible in the
slicer's toolpath preview, and the remedy (print larger via
`--print-width`, smaller nozzle, thin-wall/Arachne settings) stays in the
slicer.

Solid plate **walls** are the one exception, because slicers fail
*structurally* on them: a wall below ~one extrusion width is dropped
silently, merging the holes around it — and any plate region that wall was
holding becomes a detached island. `--min-wall` (default 0.45 mm, one
extrusion width for a 0.4 mm nozzle; 0 disables) guarantees every wall in
the emitted geometry meets the floor by shaving the adjacent hole edges —
the smallest art deviation that keeps the plate sliceable, applied only
where the plate actually pinches and reported per sheet in mm². The floor
is enforced on the final vector geometry *after* contour smoothing, so the
guarantee holds exactly in the SVG/STL you print.

## Pipeline

1. **Palette snap** — deterministic nearest-palette mapping (replaces the
   paper's K-means; the art's exact colors are preserved), plus despeckle.
2. **Color decomposition** — one binary layer per paint color, border forced
   to background so every sheet has a connected frame.
3. **Level map** — 4-connected region labeling, nesting tree (root = border
   frame, level = depth). Odd levels = the color ("hole levels"), even =
   background showing through ("island levels").
4. **Bridge-free holes (paper eq. 2)** — each hole = region ∪ everything
   nested inside it = one connected solid blob. Enclosed true-background
   regions get a background-color restore sheet (warned; see
   `--paint-background`). Tiny holes below `--min-hole-area` are dropped.
5. **Scheduling** — containment forest over all holes (across colors) +
   greedy rounds of the user color order: a nested hole always paints after
   its encloser.
6. **Simplification** — boundaries that a later sheet repaints anyway are
   free to change: 3×3 majority filter over "hole-able" pixels
   (`--simple-boundary` iterations), contour smoothing via
   `--smoothness`/100 mm Douglas-Peucker tolerance. A solidity guard keeps
   the bridge-free invariant.
7. **Validation** — bridge-free check (every hole solid and connected) and
   full recomposition against the snapped input.

## Tests

```sh
.venv/bin/python -m pytest tests/
```

Covers the containment-tree torture cases (disc, donut, concentric rings,
separate shapes, siblings), eq.-2 hole construction, schedule ordering,
and pixel-exact recomposition before and after simplification.

## Future work (out of MVP scope)

Automatic tiling across plates for fine linework; Lab-space color matching;
importance maps for semantic features (the paper's fix for lost eye
highlights); brush-vs-spray edge compensation; GUI.
