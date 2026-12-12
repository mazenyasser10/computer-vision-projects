#!/usr/bin/env python3
"""Command-line panorama stitcher.

Examples:
    python stitch.py data/samples/boat/*.jpg -o outputs/boat.jpg
    python stitch.py data/campus/ -o outputs/campus.jpg --cylindrical auto --crop
    python stitch.py imgs/ -o out.jpg --blend feather --detector orb --debug outputs/debug
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from panorama import stitch

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect(paths):
    files = []
    for p in map(Path, paths):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files or folders (any order)")
    ap.add_argument("-o", "--output", default="outputs/panorama.jpg")
    ap.add_argument("--detector", choices=["sift", "orb"], default="sift")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio-test threshold")
    ap.add_argument("--ransac-thresh", type=float, default=4.0, help="inlier reprojection error (px)")
    ap.add_argument("--opencv-ransac", action="store_true", help="use cv2.findHomography instead of our RANSAC")
    ap.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    ap.add_argument("--levels", type=int, default=5, help="pyramid levels for multiband")
    ap.add_argument("--max-dim", type=int, default=1600, help="resize so the longest side is at most this")
    ap.add_argument("--cylindrical", metavar="FOCAL", default=None,
                    help="project onto a cylinder first; focal in px or 'auto'")
    ap.add_argument("--crop", action="store_true", help="crop to a rectangle with no empty pixels")
    ap.add_argument("--debug", metavar="DIR", help="save inlier match visualisations here")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    files = collect(a.inputs)
    images = [cv2.imread(str(f)) for f in files]
    bad = [str(f) for f, im in zip(files, images) if im is None]
    if bad:
        sys.exit(f"could not read: {bad}")
    print(f"stitching {len(files)} images ...")
    t = time.time()
    res = stitch(images, detector=a.detector, ratio=a.ratio, ransac_thresh=a.ransac_thresh,
                 blender=a.blend, levels=a.levels, max_dim=a.max_dim,
                 cylindrical_focal=a.cylindrical, crop=a.crop,
                 use_opencv_ransac=a.opencv_ransac, debug_dir=a.debug)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), res.panorama)
    names = [files[k].name for k in res.order]
    print(f"done in {time.time() - t:.1f}s -> {out} ({res.panorama.shape[1]}x{res.panorama.shape[0]})")
    print(f"reference image: {files[res.reference].name}")
    print("detected left-to-right order: " + " -> ".join(names))
    if res.dropped:
        print("could not attach: " + ", ".join(files[k].name for k in res.dropped))


if __name__ == "__main__":
    main()
