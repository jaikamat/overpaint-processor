"""Command-line interface."""

from __future__ import annotations

import argparse
import sys

from .pipeline import Config, run


def _hexlist(s: str) -> list[str]:
    return [c.strip() for c in s.split(",") if c.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="overpaint",
        description="Bridge-free multi-layer stencil generator for 3D printing "
                    "(OVERPAINT, SIGGRAPH Asia 2022). Takes a limited-palette "
                    "illustration, emits per-sheet SVG + STL plus a painting guide.",
    )
    p.add_argument("input", help="input image (PNG/TIFF/BMP/lossless WebP; JPEG warns loudly)")
    p.add_argument("--palette", type=_hexlist, default=None,
                   help='comma-separated hex colors, e.g. "#ffffff,#e8732c,#1a1a1a" '
                        "(auto-detected if omitted)")
    p.add_argument("--background", default=None,
                   help="background/substrate hex color (default: transparency or "
                        "most common border color)")
    p.add_argument("--color-order", type=_hexlist, default=None,
                   help="paint sequence as comma-separated hex colors "
                        "(default: light -> dark)")
    p.add_argument("--print-width", type=float, default=200.0, metavar="MM",
                   help="physical width of the printed image area (default 200)")
    p.add_argument("--nozzle", type=float, default=0.4, metavar="MM",
                   help="nozzle diameter (default 0.4)")
    p.add_argument("--plate-thickness", type=float, default=1.0, metavar="MM",
                   help="stencil plate thickness (default 1.0)")
    p.add_argument("--min-feature", type=float, default=None, metavar="MM",
                   help="minimum printable feature size (default: 1.5 x nozzle)")
    p.add_argument("--min-feature-policy", choices=("thicken", "drop", "flag"),
                   default="thicken", help="what to do with sub-floor slots/walls")
    p.add_argument("--snap-tolerance", type=float, default=12.0,
                   help="RGB distance treated as 'near palette' (default 12)")
    p.add_argument("--despeckle", type=int, default=9, metavar="PX",
                   help="reassign snapped components smaller than this many px "
                        "(JPEG/anti-aliasing cleanup; 0 disables; default 9)")
    p.add_argument("--min-hole-area", type=float, default=0.0001,
                   help="drop holes below this fraction of sheet area (default 0.0001)")
    p.add_argument("--simple-boundary", type=int, default=3,
                   help="hole simplification iterations (default 3; 0 disables)")
    p.add_argument("--smoothness", type=float, default=15.0,
                   help="contour smoothing: tolerance of value/100 mm (default 15)")
    p.add_argument("--paint-background", choices=("auto", "never", "always"),
                   default="auto",
                   help="paint enclosed background regions with background-color "
                        "pigment (default auto: only when needed, with a warning)")
    p.add_argument("--margin", type=float, default=12.0, metavar="MM",
                   help="plate margin around the image (default 12)")
    p.add_argument("--pin-diameter", type=float, default=4.0, metavar="MM",
                   help="registration pin hole diameter (default 4)")
    p.add_argument("--registration", choices=("pins", "none"), default="pins",
                   help="registration features on every plate (default pins)")
    p.add_argument("--no-stl", action="store_true", help="skip STL output")
    p.add_argument("--out", default="./stencils", help="output directory")
    p.add_argument("--debug", action="store_true",
                   help="dump intermediate visualizations for every stage")
    a = p.parse_args(argv)

    cfg = Config(
        input_path=a.input, out_dir=a.out, palette=a.palette, background=a.background,
        color_order=a.color_order, print_width_mm=a.print_width, nozzle_mm=a.nozzle,
        plate_thickness_mm=a.plate_thickness, min_feature_mm=a.min_feature,
        min_feature_policy=a.min_feature_policy, snap_tolerance=a.snap_tolerance,
        despeckle_px=a.despeckle, min_hole_area=a.min_hole_area,
        simple_boundary=a.simple_boundary, smoothness=a.smoothness,
        paint_background=a.paint_background, margin_mm=a.margin,
        pin_diameter_mm=a.pin_diameter, registration=a.registration,
        no_stl=a.no_stl, debug=a.debug,
    )
    result = run(cfg)
    return 0 if result.bridge_free else 1


if __name__ == "__main__":
    sys.exit(main())
