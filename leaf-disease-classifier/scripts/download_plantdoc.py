"""Download the tomato part of the PlantDoc *test* split: real photos of
leaves in fields and gardens, collected from the internet. We use it as an
out-of-distribution test set ("does a lab-trained model work on real
photos?"). It covers 8 of our 10 classes.

Source: https://github.com/pratikkayal/PlantDoc-Dataset, license CC BY 4.0
(Singh et al., "PlantDoc: A Dataset for Visual Plant Disease Detection",
CoDS-COMAD 2020). Images land in data/plantdoc/<class>/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _github import download_all, list_tree, raw_url  # noqa: E402
from leafcls.classes import PLANTDOC_FOLDERS  # noqa: E402

REPO, BRANCH = "pratikkayal/PlantDoc-Dataset", "master"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--out", default="data/plantdoc")
    args = ap.parse_args()

    jobs = []
    for short, folder in PLANTDOC_FOLDERS.items():
        names = list_tree(REPO, BRANCH, f"{args.split}/{folder}", Path("data/.cache"))
        print(f"{short:24s} {len(names)} images")
        for n in names:
            jobs.append((raw_url(REPO, BRANCH, f"{args.split}/{folder}/{n}"),
                         Path(args.out) / short / n))
    got = download_all(jobs)
    print(f"downloaded {got} new files into {args.out}/ ({len(jobs)} total)")


if __name__ == "__main__":
    main()
