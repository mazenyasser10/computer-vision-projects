#!/usr/bin/env python3
"""Generate synthetic broadcast-style court images with ground truth.

  python make_synthetic.py --court basketball --n 20 --out data/synthetic
"""
import argparse
import json
from pathlib import Path

import cv2

from courtview.synth import render_scene
from courtview.templates import TEMPLATES, get_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", default="basketball", choices=sorted(TEMPLATES))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--view", default="full", choices=["full", "partial"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = get_template(args.court)
    for i in range(args.n):
        seed = args.seed + i
        img, H, players = render_scene(t, seed=seed, view=args.view)
        name = f"{args.court}_{args.view}_{seed:04d}"
        cv2.imwrite(str(out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt = {"court": args.court, "view": args.view, "seed": seed,
              "H_court_to_image": H.tolist(),
              "players": [{"court_xy": p["court_xy"].tolist(), "foot_px": p["foot_px"].tolist(),
                           "team": p["team"]} for p in players]}
        (out / f"{name}.json").write_text(json.dumps(gt, indent=2))
    print(f"wrote {args.n} images to {out}/")


if __name__ == "__main__":
    main()
