"""Fit the classical edge/texture baseline on ShanghaiTech.

    python train_classical.py --part A              # gradient-boosted trees (default)
    python train_classical.py --part A --kind ridge # plain linear regression
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from crowd.classical import ClassicalCounter, cell_features, cell_targets
from crowd.data import list_split, load_sample

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A", choices=["A", "B"])
    ap.add_argument("--kind", default="gbr", choices=["gbr", "ridge"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "classical"))
    args = ap.parse_args()

    X, y = [], []
    samples = list_split(part=args.part, split="train")
    for i, (img_p, gt_p) in enumerate(samples):
        img, _, dens = load_sample(img_p, gt_p, args.part, cache_dir=ROOT / "data" / "cache")
        feats, grid = cell_features(img)
        X.append(feats.reshape(-1, feats.shape[-1]))
        y.append(cell_targets(dens, grid).ravel())
        if (i + 1) % 50 == 0:
            print(f"features: {i + 1}/{len(samples)} images")
    X, y = np.concatenate(X), np.concatenate(y)
    print(f"fitting {args.kind} on {len(X)} cells")
    model = ClassicalCounter(args.kind).fit(X, y)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"classical_{args.kind}_part{args.part}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
