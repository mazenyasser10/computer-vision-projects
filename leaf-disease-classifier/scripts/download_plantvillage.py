"""Download a class-balanced subset of the 10 PlantVillage tomato classes.

Source: https://github.com/spMohanty/PlantVillage-Dataset (raw/color),
license CC BY-SA 3.0. Images land in data/plantvillage/<class>/.

    python scripts/download_plantvillage.py --per-class 200
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _github import download_all, list_tree, raw_url  # noqa: E402
from leafcls.classes import PLANTVILLAGE_FOLDERS  # noqa: E402

REPO, BRANCH = "spMohanty/PlantVillage-Dataset", "master"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=200,
                    help="images per class (0 = all, ~18k images)")
    ap.add_argument("--out", default="data/plantvillage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    rng = random.Random(args.seed)
    jobs = []
    for short, folder in PLANTVILLAGE_FOLDERS.items():
        names = sorted(list_tree(REPO, BRANCH, f"raw/color/{folder}", Path("data/.cache")))
        if args.per_class:
            names = rng.sample(names, min(args.per_class, len(names)))
        print(f"{short:24s} {len(names)} images")
        for n in names:
            jobs.append((raw_url(REPO, BRANCH, f"raw/color/{folder}/{n}"), out / short / n))
    got = download_all(jobs)
    print(f"downloaded {got} new files into {out}/ ({len(jobs)} total)")


if __name__ == "__main__":
    main()
