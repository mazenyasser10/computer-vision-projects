#!/usr/bin/env python3
"""Download public stitching test sets from OpenCV's opencv_extra repo.

Saved under data/samples/<set>/ (git-ignored). These stand in for the
self-captured landmark/campus photos until those exist.
"""
import argparse
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/"
SETS = {
    "boat": [f"boat{i}.jpg" for i in range(1, 7)],          # 6 images, outdoor harbour
    "budapest": [f"budapest{i}.jpg" for i in range(1, 7)],  # 6 images, city view
    "newspaper": [f"newspaper{i}.jpg" for i in range(1, 5)],  # 4 images, planar scene
    "a": [f"a{i}.png" for i in range(1, 4)],                # 3 images, indoor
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
        for name in SETS[s]:
            dst = d / name
            if not dst.exists():
                urllib.request.urlretrieve(BASE + name, dst)
        print(f"{s}: {len(SETS[s])} images in {d}")


if __name__ == "__main__":
    main()
