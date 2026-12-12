"""Write a printable ArUco reference marker (DICT_4X4_50, id 0).

Print at 100% scale ("actual size", NOT "fit to page"), then measure the black
square with a ruler and pass that number to count_coins.py --marker-mm.

    python tools/make_marker.py --mm 40 --dpi 300 --out marker_40mm.png
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coin_counter.calibration import make_marker  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mm", type=float, default=40.0, help="side length of the black square")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="marker_40mm.png")
    args = ap.parse_args()
    side = round(args.mm / 25.4 * args.dpi)
    margin = side // 4  # white quiet zone the detector needs
    marker = cv2.copyMakeBorder(make_marker(side), margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(args.out, marker)
    print(f"Wrote {args.out}: {args.mm} mm marker at {args.dpi} DPI ({side}px). Print at 100% scale.")


if __name__ == "__main__":
    main()
