"""Download real, openly licensed dashcam samples into data/ (git-ignored).

Source: udacity/CarND-LaneLines-P1, MIT License, Copyright (c) 2016-2019 Udacity, Inc.
https://github.com/udacity/CarND-LaneLines-P1  (pinned to commit below)
Highway driving in California, daytime: 6 still frames + 3 clips (~26 MB total).

    python fetch_samples.py                 # images + videos
    python fetch_samples.py --make-night    # also write darkened "simulated night" copies of the clips

The simulated-night copies are real day footage pushed through a gamma curve,
a headlight-style vignette and sensor noise. They are a stress test, NOT a
substitute for real night footage.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

COMMIT = "ce5681be7ef8140560c0e464ef2da611e40b4fc9"
BASE = f"https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/{COMMIT}/"
FILES = [f"test_images/{n}.jpg" for n in
         ("solidWhiteCurve", "solidWhiteRight", "solidYellowCurve",
          "solidYellowCurve2", "solidYellowLeft", "whiteCarLaneSwitch")] + \
        [f"test_videos/{n}.mp4" for n in ("solidWhiteRight", "solidYellowLeft", "challenge")]


def download(out: Path) -> None:
    for rel in FILES:
        dst = out / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", rel)
        urllib.request.urlretrieve(BASE + rel, dst)
    (out / "SOURCE.txt").write_text(
        "udacity/CarND-LaneLines-P1 @ " + COMMIT + "\nMIT License, Copyright (c) 2016-2019 Udacity, Inc.\n")


def simulate_night(src: Path, dst: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    yy, xx = np.mgrid[0:h, 0:w]
    pool = np.exp(-(((xx - w / 2) / (0.5 * w)) ** 2 + ((yy - h) / (0.45 * h)) ** 2))
    gain = (0.25 + 0.75 * pool)[..., None]
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        x = (f.astype(np.float32) / 255.0) ** 2.2 * gain          # darken, keep paint brighter than asphalt
        x = x * np.array([0.85, 0.95, 1.1], np.float32)            # warm sodium-light tint (BGR)
        x = x * 255 + rng.normal(0, 8, x.shape)
        vw.write(np.clip(x, 0, 255).astype(np.uint8))
    vw.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/udacity")
    ap.add_argument("--make-night", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    download(out)
    if a.make_night:
        for v in sorted((out / "test_videos").glob("*.mp4")):
            if "simnight" in v.stem:
                continue
            dst = v.with_name(v.stem + "_simnight.mp4")
            if not dst.exists():
                print("simulating night ->", dst.name)
                simulate_night(v, dst)
    print("done:", out)


if __name__ == "__main__":
    main()
