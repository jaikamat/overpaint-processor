"""End-to-end pipeline orchestration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import palette as pal
from .holes import build_holes, default_color_order, schedule
from .minfeature import enforce_min_feature, residual_subfloor_px
from .outputs import PlateSpec, sheet_polygons_mm, write_guide, write_sheet_stl, write_sheet_svg
from .simplify import simplify_sheets
from .verify import verify


@dataclass
class Config:
    input_path: str
    out_dir: str = "./stencils"
    palette: list[str] | None = None          # hex strings
    background: str | None = None             # hex
    color_order: list[str] | None = None      # hex strings, paint order
    print_width_mm: float = 200.0
    nozzle_mm: float = 0.4
    plate_thickness_mm: float = 1.0
    min_feature_mm: float | None = None       # default derived from nozzle
    min_feature_policy: str = "thicken"       # thicken | drop | flag
    snap_tolerance: float = 12.0
    despeckle_px: int = 9
    min_hole_area: float = 0.0001
    simple_boundary: int = 3
    smoothness: float = 15.0
    paint_background: str = "auto"            # auto | never | always
    margin_mm: float = 12.0
    pin_diameter_mm: float = 4.0
    registration: str = "pins"                # pins | none
    no_stl: bool = False
    debug: bool = False


@dataclass
class RunResult:
    sheets: int
    mismatch_frac: float
    bridge_free: bool
    report_lines: list[str] = field(default_factory=list)


def run(cfg: Config, log=print) -> RunResult:
    os.makedirs(cfg.out_dir, exist_ok=True)
    report: list[str] = []

    def say(msg: str) -> None:
        report.append(msg)
        log(msg)

    # --- stage 0: load + palette snap ---
    bg = pal.parse_hex(cfg.background) if cfg.background else None
    rgb, transparent = pal.load_rgb(cfg.input_path, bg)
    if bg is None:
        bg = pal.detect_background(rgb, transparent)
        say(f"detected background: {pal.to_hex(bg)}")
    if cfg.palette:
        palette = [pal.parse_hex(c) for c in cfg.palette]
    else:
        palette = pal.detect_palette(rgb, cfg.snap_tolerance)
        say(f"detected palette: {', '.join(pal.to_hex(c) for c in palette)}")

    snap = pal.snap(rgb, palette, bg, cfg.snap_tolerance, cfg.despeckle_px, transparent)
    say(f"snapped {snap.index_map.size} px to {len(snap.colors)} paint color(s) + background; "
        f"{snap.out_of_tolerance_frac:.2%} beyond snap tolerance; "
        f"despeckled {snap.despeckled_px} px")
    if snap.out_of_tolerance_frac > 0.05:
        say("WARNING: >5% of pixels are far from any palette color — check your "
            "--palette / --snap-tolerance, or the palette auto-detection missed a color.")

    h_px, w_px = snap.index_map.shape
    mm_per_px = cfg.print_width_mm / w_px
    say(f"scale: {mm_per_px:.4f} mm/px "
        f"(image {w_px}x{h_px} px -> {cfg.print_width_mm:.1f} x {h_px * mm_per_px:.1f} mm)")

    # --- stages 1-2: layers + level maps; stage 3: holes + schedule ---
    holes, level_maps, warns = build_holes(snap, cfg.min_hole_area, cfg.paint_background)
    for wmsg in warns:
        say(f"WARNING: {wmsg}")

    if cfg.color_order:
        wanted = [pal.parse_hex(c) for c in cfg.color_order]
        lut = {tuple(c): i for i, c in enumerate(snap.colors)}
        lut[tuple(snap.background)] = -1
        order = []
        for c in wanted:
            if tuple(c) not in lut:
                raise SystemExit(f"--color-order color {pal.to_hex(c)} is not in the palette")
            order.append(lut[tuple(c)])
        # ensure background sheets (if any) are schedulable even when omitted
        if -1 not in order:
            order.append(-1)
    else:
        order = default_color_order(snap)
        say("color order (light->dark): "
            + " -> ".join(pal.to_hex(snap.background if i == -1 else snap.colors[i])
                          for i in order))

    sheets = schedule(holes, snap, order)
    say(f"scheduled {len(holes)} hole(s) onto {len(sheets)} sheet(s)")

    # --- stage 4: simplification ---
    for line in simplify_sheets(sheets, cfg.simple_boundary):
        say(line)

    # --- stage 5: minimum-feature enforcement ---
    mf = enforce_min_feature(sheets, mm_per_px, cfg.nozzle_mm,
                             cfg.min_feature_mm, cfg.min_feature_policy)
    for line in mf.lines():
        say(line)
    residual = residual_subfloor_px(sheets, mf.floor_px)
    if residual and cfg.min_feature_policy != "flag":
        say(f"WARNING: {residual} px of sub-floor features remain after enforcement "
            f"(usually walls created by slot thickening); inspect debug output.")

    # --- validation ---
    vr = verify(sheets, snap)
    say(f"bridge-free check: {'PASS' if vr.bridge_free else f'FAIL ({vr.bridge_violations} sheet(s))'}")
    say(f"paint-order recomposition mismatch: {vr.mismatch_frac:.3%} of pixels "
        f"(expected sources: dropped tiny holes, min-feature edits)")

    # --- outputs ---
    spec = PlateSpec(
        image_w_mm=w_px * mm_per_px, image_h_mm=h_px * mm_per_px,
        margin_mm=cfg.margin_mm, pin_diameter_mm=cfg.pin_diameter_mm,
        registration=cfg.registration, thickness_mm=cfg.plate_thickness_mm,
    )
    for sheet in sheets:
        polys = sheet_polygons_mm(sheet, mm_per_px, cfg.smoothness, spec)
        base = os.path.join(cfg.out_dir, f"sheet_{sheet.index + 1:02d}_{sheet.hex.lstrip('#')}")
        write_sheet_svg(base + ".svg", sheet, polys, spec, len(sheets))
        if not cfg.no_stl:
            err = write_sheet_stl(base + ".stl", polys, spec)
            if err:
                say(f"sheet {sheet.index + 1} STL: {err}")
    write_guide(cfg.out_dir, sheets, spec, pal.to_hex(snap.background), warns)
    say(f"wrote {len(sheets)} sheet SVG(s)"
        + ("" if cfg.no_stl else " + STL(s)") + f", guide.txt, guide.svg -> {cfg.out_dir}")

    if cfg.debug:
        from .debugviz import dump_debug
        dump_debug(cfg.out_dir, snap, level_maps, sheets, vr.composite, vr.mismatch_mask)
        say(f"debug visualizations -> {os.path.join(cfg.out_dir, 'debug')}")

    with open(os.path.join(cfg.out_dir, "report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")

    return RunResult(sheets=len(sheets), mismatch_frac=vr.mismatch_frac,
                     bridge_free=vr.bridge_free, report_lines=report)
