#!/usr/bin/env python3
"""Generate a synthetic test set of document / ID card photos with known corners.

  python make_synthetic.py --n 50 --out data/synthetic
"""
import argparse

from docscan.synth import generate

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="data/synthetic")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--id-frac", type=float, default=0.3, help="fraction of ID cards (rest are pages)")
a = ap.parse_args()
out = generate(a.out, a.n, a.seed, a.id_frac)
print(f"wrote {a.n} samples to {out}/images, labels in {out}/labels.json")
