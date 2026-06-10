"""Output writers: per-sheet SVG, painting guide, per-sheet STL plates.

Every plate shares the same outline and registration features (4 corner pin
holes plus a 5th asymmetric keying hole near the top-left corner) so the
stack can only assemble one way and every layer drops into the same
position — overpainting depends on precise alignment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon, box

from .holes import Sheet
from .palette import to_hex
from .vectorize import mask_to_polygons_mm


@dataclass
class PlateSpec:
    image_w_mm: float
    image_h_mm: float
    margin_mm: float = 12.0
    pin_diameter_mm: float = 4.0
    registration: str = "pins"        # pins | none
    thickness_mm: float = 1.0

    @property
    def plate_w(self) -> float:
        return self.image_w_mm + 2 * self.margin_mm

    @property
    def plate_h(self) -> float:
        return self.image_h_mm + 2 * self.margin_mm

    def pin_centers(self) -> list[tuple[float, float]]:
        if self.registration != "pins":
            return []
        inset = self.margin_mm / 2.0
        w, h = self.plate_w, self.plate_h
        pins = [(inset, inset), (w - inset, inset),
                (inset, h - inset), (w - inset, h - inset)]
        # Asymmetric keying hole: makes flips/rotations physically impossible.
        pins.append((inset + 2.5 * self.pin_diameter_mm, inset))
        return pins

    def pin_polygons(self) -> list[Polygon]:
        r = self.pin_diameter_mm / 2.0
        return [Point(x, y).buffer(r, quad_segs=24) for x, y in self.pin_centers()]


def sheet_polygons_mm(sheet: Sheet, mm_per_px: float, smoothness: float,
                      spec: PlateSpec) -> list[Polygon]:
    """Hole polygons in plate coordinates (image offset by the margin)."""
    polys = mask_to_polygons_mm(sheet.mask, mm_per_px, smoothness)
    from shapely.affinity import translate
    return [translate(p, xoff=spec.margin_mm, yoff=spec.margin_mm) for p in polys]


def _poly_path(poly: Polygon) -> str:
    def ring(coords):
        pts = list(coords)
        d = f"M {pts[0][0]:.3f},{pts[0][1]:.3f} "
        d += " ".join(f"L {x:.3f},{y:.3f}" for x, y in pts[1:])
        return d + " Z"
    parts = [ring(poly.exterior.coords)]
    parts += [ring(i.coords) for i in poly.interiors]
    return " ".join(parts)


def write_sheet_svg(path: str, sheet: Sheet, holes: list[Polygon],
                    spec: PlateSpec, n_sheets: int) -> None:
    w, h = spec.plate_w, spec.plate_h
    fill = sheet.hex
    label = f"sheet {sheet.index + 1}/{n_sheets} - paint {fill}"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
        f'viewBox="0 0 {w:.3f} {h:.3f}">',
        f'  <title>{label}</title>',
        f'  <rect x="0" y="0" width="{w:.3f}" height="{h:.3f}" '
        f'fill="#e8e8e8" stroke="#333" stroke-width="0.3"/>',
        f'  <g fill="{fill}" fill-rule="evenodd" stroke="#000" stroke-width="0.1">',
    ]
    for p in holes:
        lines.append(f'    <path d="{_poly_path(p)}"/>')
    lines.append("  </g>")
    if spec.registration == "pins":
        r = spec.pin_diameter_mm / 2.0
        for x, y in spec.pin_centers():
            lines.append(
                f'  <circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}" '
                f'fill="#ffffff" stroke="#000" stroke-width="0.1"/>'
            )
    lines.append(
        f'  <text x="{spec.margin_mm:.1f}" y="{h - spec.margin_mm / 3:.1f}" '
        f'font-size="{min(4.0, spec.margin_mm / 3):.1f}" font-family="monospace" '
        f'fill="#333">{label}</text>'
    )
    lines.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_guide(out_dir: str, sheets: list[Sheet], spec: PlateSpec,
                background_hex: str, warnings_: list[str]) -> None:
    txt = [
        "OVERPAINT painting guide",
        "========================",
        "",
        f"Background / substrate color: {background_hex}",
        f"Plate: {spec.plate_w:.1f} x {spec.plate_h:.1f} mm, "
        f"{spec.thickness_mm:.2f} mm thick",
        "",
        "Requirements: OPAQUE pigments; let each layer DRY fully before the next.",
        "Align every plate on the registration pins; the 5th keying hole only",
        "fits one way.",
        "",
        "Paint in this exact order:",
        "",
    ]
    for s in sheets:
        note = " (background restore)" if s.color_index == -1 else ""
        txt.append(f"  {s.index + 1:2d}. sheet_{s.index + 1:02d}  color {s.hex}"
                   f"  ({len(s.holes)} hole(s)){note}")
    if warnings_:
        txt += ["", "Notes:"] + [f"  - {w}" for w in warnings_]
    with open(os.path.join(out_dir, "guide.txt"), "w") as f:
        f.write("\n".join(txt) + "\n")

    # Simple visual key sheet.
    row_h, sw = 12, 18
    h = row_h * (len(sheets) + 1) + 8
    g = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="140mm" height="{h}mm" '
        f'viewBox="0 0 140 {h}">',
        '  <text x="4" y="9" font-size="5" font-family="monospace">'
        "OVERPAINT key - paint top to bottom, dry between</text>",
    ]
    for s in sheets:
        y = row_h * (s.index + 1) + 4
        note = " (bg restore)" if s.color_index == -1 else ""
        g.append(f'  <rect x="4" y="{y}" width="{sw}" height="{row_h - 3}" '
                 f'fill="{s.hex}" stroke="#000" stroke-width="0.3"/>')
        g.append(f'  <text x="{sw + 8}" y="{y + row_h - 6}" font-size="4.2" '
                 f'font-family="monospace">{s.index + 1}. sheet_{s.index + 1:02d}  '
                 f'{s.hex}  {len(s.holes)} hole(s){note}</text>')
    g.append("</svg>")
    with open(os.path.join(out_dir, "guide.svg"), "w") as f:
        f.write("\n".join(g) + "\n")


def write_sheet_stl(path: str, holes: list[Polygon], spec: PlateSpec) -> str | None:
    """Extrude plate = outline - holes - pins. Returns an error string or None.

    Plate is built in y-up coordinates (mirror of the SVG's y-down) so the
    printed top face matches the SVG/visual orientation.
    """
    try:
        import trimesh
    except ImportError as e:
        return f"trimesh unavailable ({e}); skipped STL"

    h = spec.plate_h

    def flip(poly: Polygon) -> Polygon:
        from shapely.affinity import scale as _scale
        return _scale(poly, xfact=1, yfact=-1, origin=(0, h / 2.0))

    plate = box(0, 0, spec.plate_w, spec.plate_h)
    for p in holes + spec.pin_polygons():
        plate = plate.difference(flip(p))

    geoms = [plate] if plate.geom_type == "Polygon" else [
        g for g in plate.geoms if g.geom_type == "Polygon"
    ]
    meshes = []
    for g in geoms:
        try:
            meshes.append(trimesh.creation.extrude_polygon(g, height=spec.thickness_mm))
        except Exception as e:  # triangulation backends can be picky
            return f"extrusion failed: {e}"
    mesh = trimesh.util.concatenate(meshes)
    mesh.export(path)
    if not mesh.is_watertight:
        return "exported, but mesh is not watertight; check in slicer"
    return None
