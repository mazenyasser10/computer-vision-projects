"""Make a stratified train/val/test split of data/plantvillage and save it
to data/splits.json so both models see exactly the same images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leafcls.classes import CLASSES  # noqa: E402
from leafcls.data import list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/plantvillage")
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.data)
    paths, labels = list_images(root)
    rel = [str(p.relative_to(root)) for p in paths]
    tr, te, ytr, yte = train_test_split(rel, labels, test_size=args.test,
                                        stratify=labels, random_state=args.seed)
    tr, va, ytr, yva = train_test_split(tr, ytr, test_size=args.val / (1 - args.test),
                                        stratify=ytr, random_state=args.seed)
    splits = {name: [[p, CLASSES[y]] for p, y in zip(ps, ys)]
              for name, ps, ys in [("train", tr, ytr), ("val", va, yva), ("test", te, yte)]}
    Path(args.out).write_text(json.dumps({"data_root": str(root), "seed": args.seed,
                                          "splits": splits}, indent=1))
    print({k: len(v) for k, v in splits.items()}, "->", args.out)


if __name__ == "__main__":
    main()
