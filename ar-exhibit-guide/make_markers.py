#!/usr/bin/env python3
"""Generate everything you need to print: ArUco exhibit markers, the ChArUco
calibration board, and the sample image target.

    python make_markers.py                    # ids from exhibits.json
    python make_markers.py --ids 0 1 2 3 --length-cm 15
"""
import argparse
from pathlib import Path

import cv2

from ar_guide.content import ExhibitCatalog
from ar_guide.markers import a4_sheet, aruco_tile, charuco_page, sample_image_target, save_print


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exhibits", default="exhibits.json")
    ap.add_argument("--ids", type=int, nargs="*", help="marker ids (default: numeric keys in exhibits.json)")
    ap.add_argument("--length-cm", type=float, help="printed black-square size (default: from exhibits.json)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="markers")
    args = ap.parse_args()

    cat = ExhibitCatalog.load(args.exhibits)
    ids = args.ids if args.ids else sorted(int(k) for k in cat.exhibits if k.isdigit())
    out = Path(args.out)
    tiles = []
    for i in ids:
        L = args.length_cm / 100 if args.length_cm else cat.marker_length(i)
        tiles.append(aruco_tile(i, cat.dictionary, L, args.dpi))
    save_print(a4_sheet(tiles, args.dpi), out / "aruco_markers", args.dpi)
    save_print([charuco_page(args.dpi)], out / "charuco_board", args.dpi)
    target = out / "sample_image_target.png"
    if not target.exists():
        cv2.imwrite(str(target), sample_image_target())
    print(f"Wrote markers for ids {ids} ({cat.dictionary}) and the ChArUco board to {out}/")
    print("Print at 100% / 'actual size' and measure the black square with a ruler.")


if __name__ == "__main__":
    main()
