#!/usr/bin/env python3
"""Download real, public photo series for stitching (OpenCV test data and two GitHub tutorials).

Saved under data/samples/<set>/ (git-ignored). These stand in for the
self-captured landmark/campus photos until those exist.
"""
import argparse
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/"
OPENCV = RAW + "opencv/opencv_extra/4.x/testdata/stitching/"
STREET = RAW + "kushalvyas/Python-Multiple-Image-Stitching/master/images/"
WEIR = RAW + "OpenStitching/stitching_tutorial/master/imgs/"
# set name -> list of (url, local file name). All are real hand-held photo series.
SETS = {
    "boat": [(OPENCV + f"boat{i}.jpg", f"boat{i}.jpg") for i in range(1, 7)],      # river panorama, >180 deg
    "budapest": [(OPENCV + f"budapest{i}.jpg", f"budapest{i}.jpg") for i in range(1, 7)],  # 2x3 grid of a map
    "newspaper": [(OPENCV + f"newspaper{i}.jpg", f"newspaper{i}.jpg") for i in range(1, 5)],
    "a": [(OPENCV + f"a{i}.png", f"a{i}.png") for i in range(1, 4)],                # indoor
    # street between buildings, closest public stand-in for a campus courtyard (S4 is missing upstream)
    "street": [(STREET + f"S{i}.jpg", f"S{i}.jpg") for i in (1, 2, 3, 5, 6)],
    "weir": [(WEIR + f"weir_{i}.jpg", f"weir_{i}.jpg") for i in range(1, 4)],     # stone walls + river
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sets", nargs="*", help=f"subset of {list(SETS)} (default: all)")
    ap.add_argument("--out", default="data/samples")
    a = ap.parse_args()
    for s in a.sets or list(SETS):
        if s not in SETS:
            ap.error(f"unknown set {s!r}; choose from {list(SETS)}")
        d = Path(a.out) / s
        d.mkdir(parents=True, exist_ok=True)
        for url, name in SETS[s]:
            dst = d / name
            if not dst.exists():
                urllib.request.urlretrieve(url, dst)
        print(f"{s}: {len(SETS[s])} images in {d}")


if __name__ == "__main__":
    main()
