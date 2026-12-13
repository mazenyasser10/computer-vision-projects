"""Rectify + clean up one photo or a folder of photos.

    python scripts/run.py photo.jpg                      # -> outputs/photo_enhanced.png
    python scripts/run.py data/real/ --debug --ocr       # whole folder, stage contact sheets, OCR text
    python scripts/run.py photo.jpg --corners 120,80 900,95 910,600 110,580   # manual corners (TL TR BR BL)
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rectifier import ISPConfig, binarize, contact_sheet, process  # noqa: E402
from rectifier.ocr import auto_orient, run_ocr, tesseract_available  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("-o", "--out", default="outputs", help="output folder (default: outputs/)")
    ap.add_argument("--corners", nargs=4, metavar="X,Y", help="manual corners TL TR BR BL, skips detection")
    ap.add_argument("--wb", default="shades_of_gray", choices=["none", "gray_world", "shades_of_gray", "white_patch"])
    ap.add_argument("--flatten", default="lab", choices=["none", "lab", "per_channel"])
    ap.add_argument("--clahe", action="store_true", help="add CLAHE after shading correction (off by default, see README)")
    ap.add_argument("--clahe-clip", type=float, default=1.2)
    ap.add_argument("--width", type=int, default=1000, help="long side of the rectified output, px")
    ap.add_argument("--binary", action="store_true", help="also save an adaptive-threshold 'scan'")
    ap.add_argument("--debug", action="store_true", help="save a contact sheet of every stage")
    ap.add_argument("--ocr", action="store_true", help="print Tesseract OCR of the enhanced card")
    ap.add_argument("--orient", action="store_true",
                    help="with --ocr: rotate the output 0/90/180/270 to the most readable orientation")
    args = ap.parse_args()

    paths: list[str] = []
    for p in args.inputs:
        if os.path.isdir(p):
            paths += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXTS))
        else:
            paths.append(p)
    if not paths:
        print("no images found", file=sys.stderr)
        return 1
    corners = None
    if args.corners:
        corners = np.array([[float(v) for v in c.split(",")] for c in args.corners], np.float32)
    cfg = ISPConfig(wb=args.wb, flatten=None if args.flatten == "none" else args.flatten,
                    clahe=args.clahe, clahe_clip=args.clahe_clip)
    if args.ocr and not tesseract_available():
        print("warning: Tesseract not found, skipping OCR (see README)", file=sys.stderr)
        args.ocr = False

    os.makedirs(args.out, exist_ok=True)
    failed = 0
    for path in paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path}: cannot read", file=sys.stderr)
            failed += 1
            continue
        stem = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0])
        res = process(img, corners=corners, isp=cfg, out_long=args.width)
        if not res.ok:
            print(f"{path}: no card found (try --corners)")
            failed += 1
            continue
        if args.ocr and args.orient:
            res.enhanced, deg = auto_orient(res.enhanced)
            if deg:
                print(f"  rotated {deg} deg clockwise")
        cv2.imwrite(stem + "_rectified.png", res.rectified)
        cv2.imwrite(stem + "_enhanced.png", res.enhanced)
        if args.binary:
            cv2.imwrite(stem + "_binary.png", binarize(res.enhanced))
        if args.debug:
            cv2.imwrite(stem + "_stages.jpg", contact_sheet(res.stages))
        c = " ".join(f"{x:.0f},{y:.0f}" for x, y in res.corners)
        print(f"{path}: {res.method}  corners {c}")
        if args.ocr:
            print("  " + run_ocr(res.enhanced).strip().replace("\n", "\n  "))
    return 1 if failed == len(paths) else 0


if __name__ == "__main__":
    sys.exit(main())
