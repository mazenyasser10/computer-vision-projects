#!/usr/bin/env python3
"""Stitch one image set with each blender and save a side-by-side comparison.

Useful for the report: shows the visible seams of no blending, the ghosting
of feathering, and multi-band blending.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panorama import stitch  # noqa: E402
from stitch import collect  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", default="outputs/blend_comparison.jpg")
    ap.add_argument("--cylindrical", default=None)
    a = ap.parse_args()
    images = [cv2.imread(str(f)) for f in collect(a.inputs)]
    rows = []
    for name in ["none", "feather", "multiband"]:
        pano = stitch(images, blender=name, cylindrical_focal=a.cylindrical).panorama
        pano = pano.copy()
        cv2.putText(pano, name, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        rows.append(pano)
    w = min(r.shape[1] for r in rows)
    rows = [cv2.resize(r, (w, int(r.shape[0] * w / r.shape[1]))) for r in rows]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.output, np.vstack(rows))
    print(f"saved {a.output}")


if __name__ == "__main__":
    main()
