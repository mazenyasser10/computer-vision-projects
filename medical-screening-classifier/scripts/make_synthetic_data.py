"""Make a tiny fake dataset in the same folder layout, for smoke-testing the
pipeline without downloading anything. The "pneumonia" images get a bright
blurry blob in one lung field; the model should learn that quickly.

    python scripts/make_synthetic_data.py --out data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def fake_xray(rng, abnormal: bool, size=160):
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = 0.25 + 0.1 * rng.standard_normal((size, size))
    for cx in (0.3, 0.7):  # two dark "lungs"
        img -= 0.2 * (((xx - cx) / 0.16) ** 2 + ((yy - 0.5) / 0.3) ** 2 < 1)
    if abnormal:
        cx, cy = rng.choice([0.3, 0.7]), rng.uniform(0.4, 0.65)
        img += 0.45 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.006))
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--n-normal", type=int, default=40)
    ap.add_argument("--n-pneumonia", type=int, default=100)  # imbalanced on purpose, like the real data
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    for split, scale in (("train", 1.0), ("test", 0.4)):
        for cls, n in (("NORMAL", args.n_normal), ("PNEUMONIA", args.n_pneumonia)):
            d = args.out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(int(n * scale)):
                kind = "" if cls == "NORMAL" else ("_bacteria" if i % 3 else "_virus")
                fake_xray(rng, cls == "PNEUMONIA").save(d / f"img{i:04d}{kind}.jpeg")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
