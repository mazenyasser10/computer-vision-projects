"""Generate synthetic harsh-light ID/tag photos with ground truth.

    python scripts/make_synthetic.py --n 50 --out data/synthetic
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rectifier.synth import write_dataset  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=0.8, help="0 = flat light, 1 = very harsh")
    a = ap.parse_args()
    paths = write_dataset(a.out, a.n, a.seed, a.strength)
    print(f"wrote {len(paths)} images + .json ground truth to {a.out}/")
