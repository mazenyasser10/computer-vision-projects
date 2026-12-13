"""Count Egyptian coins in an overhead photo and report the total value.

Examples:
    python count_coins.py photo.jpg                      # ArUco marker in frame (40 mm)
    python count_coins.py photo.jpg --marker-mm 50
    python count_coins.py photo.jpg --px-per-mm 4.2      # no marker, known scale
    python count_coins.py photo.jpg --no-color           # size-only (baseline) binning
    python count_coins.py photo.jpg --auto-scale         # no marker: scale from gold/bimetal coins
    python count_coins.py photos/ --out outputs/         # a whole folder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from coin_counter.pipeline import CoinCounter, annotate

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("--out", default="outputs", help="folder for annotated images and JSON")
    ap.add_argument("--marker-mm", type=float, default=40.0, help="printed ArUco marker side length in mm")
    ap.add_argument("--px-per-mm", type=float, default=None, help="skip the marker and use this scale")
    ap.add_argument("--auto-scale", action="store_true",
                    help="if no marker is found, take the scale from gold/bimetal coins instead of failing")
    ap.add_argument("--no-color", action="store_true", help="disable the colour check (size only)")
    ap.add_argument("--show", action="store_true", help="open a window with the result")
    args = ap.parse_args()

    src = Path(args.input)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT) if src.is_dir() else [src]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counter = CoinCounter(marker_side_mm=args.marker_mm, use_color=not args.no_color)

    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p}: could not read")
            continue
        try:
            result = counter.count(img, px_per_mm=args.px_per_mm, auto_scale=args.auto_scale)
        except ValueError as e:
            print(f"{p}: {e}")
            continue
        summary = result.summary()
        counts = ", ".join(f"{v} x {k}" for k, v in result.counts.items() if v)
        print(f"{p.name}: {summary['num_coins']} coins ({counts}) = {summary['total_egp']:.2f} EGP")
        vis = annotate(img, result)
        cv2.imwrite(str(out / f"{p.stem}_annotated.jpg"), vis)
        (out / f"{p.stem}_result.json").write_text(json.dumps(summary, indent=2))
        if args.show:
            cv2.imshow("coins", vis)
            cv2.waitKey(0)


if __name__ == "__main__":
    main()
