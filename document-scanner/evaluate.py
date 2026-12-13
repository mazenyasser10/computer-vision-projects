#!/usr/bin/env python3
"""Benchmark the corner detectors against labelled corners.

Works on the synthetic set (labels.json written by make_synthetic.py) and on
your own photos once labelled with label_corners.py (same JSON format).

  python evaluate.py data/synthetic
  python evaluate.py data/real --methods contour hough auto

Metrics per method:
  detect rate   share of images where a quad was returned
  success@2%    share where every corner is within 2% of the image diagonal
  mean / median corner error in pixels (over detected images)
  ms/image      detection time
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from docscan import detect_corners, order_corners


def corner_error(pred, gt):
    return np.linalg.norm(order_corners(pred) - order_corners(gt), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with images/ and labels.json")
    ap.add_argument("--methods", nargs="+", default=["contour", "hough", "auto"])
    ap.add_argument("--tol", type=float, default=0.02, help="success tolerance as fraction of diagonal")
    ap.add_argument("--csv", default=None, help="write per-image results here")
    a = ap.parse_args()

    root = Path(a.folder)
    labels = json.loads((root / "labels.json").read_text())
    rows = []
    print(f"{len(labels)} labelled images in {root}\n")
    print(f"{'method':8s} {'subset':6s} {'n':>4s} {'detect':>7s} {'succ@' + str(int(a.tol*100)) + '%':>8s} "
          f"{'mean px':>8s} {'med px':>7s} {'ms/img':>7s}")
    for m in a.methods:
        res = []
        for name, lab in labels.items():
            img = cv2.imread(str(root / "images" / name))
            gt = np.array(lab["corners"], np.float32)
            diag = float(np.hypot(*img.shape[:2]))
            t0 = time.perf_counter()
            det = detect_corners(img, m)
            dt = (time.perf_counter() - t0) * 1000
            err = corner_error(det.corners, gt) if det.ok else None
            r = {"image": name, "kind": lab.get("kind", "real"), "method": m, "detected": det.ok,
                 "used": det.method, "max_err_px": float(err.max()) if det.ok else np.nan,
                 "mean_err_px": float(err.mean()) if det.ok else np.nan,
                 "success": bool(det.ok and err.max() < a.tol * diag), "ms": dt}
            res.append(r)
        rows += res
        kinds = sorted({r["kind"] for r in res})
        for subset in ["all"] + (kinds if len(kinds) > 1 else []):
            sub = [r for r in res if subset == "all" or r["kind"] == subset]
            errs = [r["mean_err_px"] for r in sub if r["detected"]]
            print(f"{m:8s} {subset:6s} {len(sub):4d} {np.mean([r['detected'] for r in sub]):7.0%} "
                  f"{np.mean([r['success'] for r in sub]):8.0%} "
                  f"{np.mean(errs) if errs else float('nan'):8.1f} {np.median(errs) if errs else float('nan'):7.1f} "
                  f"{np.mean([r['ms'] for r in sub]):7.0f}")
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-image results: {a.csv}")


if __name__ == "__main__":
    main()
