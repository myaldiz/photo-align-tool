"""Command-line interface: list-presets | assess | process | sheet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from . import crop as cropmod
from . import report as reportmod
from .config import DEFAULT_DPI, OUTPUT_DIR
from .loader import read_image_bgr
from .pipeline import analyze, process_preset
from .presets import list_presets, load_all, load_preset
from .tiling import layout_sheets, render_sheets_pdf


def _load_image(path):
    try:
        return read_image_bgr(path)  # colour-managed -> sRGB BGR
    except (OSError, ValueError) as e:
        sys.exit(f"error: could not read image {path!r}: {e}")


def _stem(path):
    return Path(path).stem


# --------------------------------------------------------------------------- #
def cmd_list_presets(args):
    presets = load_all()
    for name, p in presets.items():
        print(f"{name:<18} {p.document}")
        print(f"  {p.width_mm:g}x{p.height_mm:g}mm @ {p.default_dpi}dpi, "
              f"head {p.head_height_mm.min:g}-{p.head_height_mm.max:g}mm, "
              f"bg {p.background.type}")
    return 0


def cmd_assess(args):
    preset = load_preset(args.preset)
    img = _load_image(args.image)
    print(f"Analyzing {args.image} for preset '{preset.name}' ...")
    an = analyze(img)
    crop_bgr, plan, qreport, bg_stats = process_preset(
        an, preset, dpi=args.dpi, replace_bg=args.replace_bg)

    out = Path(args.out)
    base = f"{_stem(args.image)}_{preset.name}"
    preview = reportmod.draw_preview(img, an.face, an.crown, plan)
    out.mkdir(parents=True, exist_ok=True)
    prev_path = out / f"{base}_assess.png"
    cv2.imwrite(str(prev_path), preview)
    json_path = reportmod.write_json(out / f"{base}_report.json", preset, qreport, plan, bg_stats)

    print()
    print(reportmod.format_report(preset, qreport, plan))
    print()
    print(f"Annotated preview: {prev_path}")
    print(f"JSON report      : {json_path}")
    print("\nReview the preview, fix anything flagged, then run `papt process ... --approve`.")
    return 0


def cmd_process(args):
    names = [args.preset] + list(args.also or [])
    presets = [load_preset(n) for n in names]
    img = _load_image(args.image)

    if not args.approve:
        print("No --approve given: showing assessment for the primary preset only.\n")
        a = argparse.Namespace(image=args.image, preset=args.preset, dpi=args.dpi,
                               replace_bg=args.replace_bg, out=args.out)
        return cmd_assess(a)

    print(f"Analyzing {args.image} ...")
    an = analyze(img)
    out = Path(args.out)
    for preset in presets:
        crop_bgr, plan, qreport, bg_stats = process_preset(
            an, preset, dpi=args.dpi, replace_bg=args.replace_bg)
        base = f"{_stem(args.image)}_{preset.name}"
        paths = cropmod.save_print_files(crop_bgr, out, base, plan.dpi)
        digital = {}
        if preset.digital and not args.no_digital:
            digital = cropmod.save_digital_variant(
                crop_bgr, out, base, preset.digital, plan.dpi)
        reportmod.write_json(out / f"{base}_report.json", preset, qreport, plan, bg_stats,
                             extra={"outputs": {**paths, **digital}})

        hh = plan.compliance["head_height"]
        print(f"\n== {preset.document} ==")
        print(f"  size     : {plan.out_w}x{plan.out_h}px = {preset.width_mm:g}x{preset.height_mm:g}mm @ {plan.dpi:g}dpi")
        print(f"  head     : {hh['value_mm']:.1f}mm ({'OK' if hh['ok'] else 'OUT OF RANGE'} "
              f"{hh['min']:g}-{hh['max']:g})")
        print(f"  quality  : {qreport.verdict}")
        print(f"  jpeg     : {paths['jpeg']}")
        print(f"  png      : {paths['png']}")
        if digital:
            print(f"  digital  : {digital['digital']} ({digital['bytes']//1024}KB, q{digital['quality']}, {digital['px'][0]}x{digital['px'][1]})")
    print("\nDone. See PRINTING.md for Canon PRO-300 settings.")
    return 0


def _parse_add(spec):
    if ":" in spec:
        name, n = spec.split(":", 1)
        return name, int(n)
    return spec, 1


def cmd_sheet(args):
    adds = [_parse_add(s) for s in args.add]
    img = _load_image(args.image)
    print(f"Analyzing {args.image} ...")
    an = analyze(img)

    tiles = []
    for name, count in adds:
        preset = load_preset(name)
        crop_bgr, plan, qreport, _ = process_preset(
            an, preset, dpi=args.dpi, replace_bg=args.replace_bg)
        for _ in range(count):
            tiles.append({"img_bgr": crop_bgr, "w_mm": preset.width_mm,
                          "h_mm": preset.height_mm, "label": preset.name})
        print(f"  + {count} x {preset.name} ({preset.width_mm:g}x{preset.height_mm:g}mm)")

    layout = layout_sheets(tiles, paper=args.paper,
                           margin_mm=args.margin_mm, gap_mm=args.gap_mm,
                           cut_guides=not args.no_cut_guides,
                           crop_marks=not args.no_cut_guides)
    base = f"{_stem(args.image)}_sheet"
    out_path = Path(args.out) / f"{base}_{args.paper}.pdf"
    pdf_path = render_sheets_pdf(layout, tiles, args.dpi, out_path)
    print(f"\nWrote {len(layout.pages)} page(s) on {args.paper.upper()} @ {args.dpi}dpi:")
    print(f"  {pdf_path}")
    print("\nPrint at 100% / Actual Size (no scaling). See PRINTING.md.")
    return 0


# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(prog="papt", description="Passport/visa photo toolkit.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-presets", help="show available document presets").set_defaults(
        func=cmd_list_presets)

    a = sub.add_parser("assess", help="detect + quality-assess + proposed crop (no files cropped)")
    a.add_argument("image")
    a.add_argument("--preset", required=True)
    a.add_argument("--dpi", type=float, default=None)
    a.add_argument("--replace-bg", action="store_true", help="assess against a replaced background")
    a.add_argument("--out", default=str(OUTPUT_DIR))
    a.set_defaults(func=cmd_assess)

    pr = sub.add_parser("process", help="crop and export final files (requires --approve)")
    pr.add_argument("image")
    pr.add_argument("--preset", required=True)
    pr.add_argument("--also", nargs="*", default=[], help="additional presets to also export")
    pr.add_argument("--dpi", type=float, default=None)
    pr.add_argument("--replace-bg", action="store_true")
    pr.add_argument("--no-digital", action="store_true")
    pr.add_argument("--approve", action="store_true", help="actually write the cropped outputs")
    pr.add_argument("--out", default=str(OUTPUT_DIR))
    pr.set_defaults(func=cmd_process)

    sh = sub.add_parser("sheet", help="build tiled print sheets (Letter/A4)")
    sh.add_argument("image")
    sh.add_argument("--add", action="append", required=True,
                    help="preset[:count], e.g. --add turkey_passport:4 --add schengen_visa:2")
    sh.add_argument("--paper", choices=["letter", "a4", "a5", "4x6", "4x6-portrait"], default="a4")
    sh.add_argument("--dpi", type=float, default=DEFAULT_DPI)
    sh.add_argument("--replace-bg", action="store_true")
    sh.add_argument("--margin-mm", type=float, default=6.0, help="page margin (mm)")
    sh.add_argument("--gap-mm", type=float, default=4.0, help="gap between tiles (mm)")
    sh.add_argument("--no-cut-guides", action="store_true")
    sh.add_argument("--out", default=str(OUTPUT_DIR))
    sh.set_defaults(func=cmd_sheet)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
