"""Evaluate counters on the ShanghaiTech test split (MAE / RMSE of the image count).

    python evaluate.py --part A --classical outputs/classical/classical_gbr_partA.pkl \
                       --cnn outputs/cnn/light_partA.pt --json outputs/results_partA.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crowd.data import list_split, load_sample
from crowd.estimators import load_estimator

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A", choices=["A", "B"])
    ap.add_argument("--classical", nargs="*", default=[], help="classical .pkl files")
    ap.add_argument("--cnn", nargs="*", default=[], help="CNN .pt checkpoints")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    samples = list_split(part=args.part, split="test")
    gts = []
    data = []
    for img_p, gt_p in samples:
        img, pts, _ = load_sample(img_p, gt_p, args.part, cache_dir=ROOT / "data" / "cache")
        data.append(img); gts.append(len(pts))
    gts = np.array(gts, float)
    results = {"part": args.part, "n_test": len(samples), "mean_gt_count": float(gts.mean()), "methods": {}}

    # Trivial baseline: always predict the mean training count.
    train_mean = np.mean([len(load_sample(i, g, args.part, ROOT / "data" / "cache")[1])
                          for i, g in list_split(part=args.part, split="train")])
    errs = train_mean - gts
    results["methods"]["mean_count_baseline"] = {"mae": float(np.abs(errs).mean()),
                                                 "rmse": float(np.sqrt((errs ** 2).mean()))}

    for path in [*args.classical, *args.cnn]:
        est = load_estimator(path)
        preds = np.array([est.density(img).sum() for img in data])
        errs = preds - gts
        results["methods"][Path(path).stem] = {"mae": float(np.abs(errs).mean()),
                                               "rmse": float(np.sqrt((errs ** 2).mean()))}
    for k, v in results["methods"].items():
        print(f"{k:28s} MAE {v['mae']:7.1f}   RMSE {v['rmse']:7.1f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
