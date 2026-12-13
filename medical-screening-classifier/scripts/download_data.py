"""Download the chest X-ray pneumonia dataset (Kermany et al., 2018).

Source:  https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Origin:  https://data.mendeley.com/datasets/rscbjbr9sj/2  (CC BY 4.0)
Size:    ~1.2 GB zipped, 5,856 JPEG images.

Option A (Kaggle API):
    pip install kaggle
    # put your API token in ~/.kaggle/kaggle.json (Kaggle > Settings > Create New Token)
    python scripts/download_data.py --out data

Option B (manual): download the zip from either link above, then
    python scripts/download_data.py --zip ~/Downloads/archive.zip --out data

Both end with:  data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

KAGGLE_SLUG = "paultimothymooney/chest-xray-pneumonia"


def find_root(base: Path) -> Path | None:
    """The archive nests folders (and ships a duplicate + __MACOSX); find the real root."""
    for cand in sorted(base.rglob("train"), key=lambda p: len(p.parts)):
        if "__MACOSX" in cand.parts:
            continue
        if (cand / "NORMAL").is_dir() and (cand / "PNEUMONIA").is_dir():
            return cand.parent
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--zip", type=Path, help="already downloaded archive")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "chest_xray"
    if find_root(target) == target:
        print(f"already present: {target}")
        return

    zip_path = args.zip
    if zip_path is None:
        if shutil.which("kaggle") is None:
            sys.exit("kaggle CLI not found. `pip install kaggle` and add ~/.kaggle/kaggle.json, "
                     "or download the zip by hand and pass --zip.")
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(args.out)], check=True)
        zip_path = args.out / "chest-xray-pneumonia.zip"

    tmp = args.out / "_extract"
    print(f"extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    root = find_root(tmp)
    if root is None:
        sys.exit("could not find train/NORMAL and train/PNEUMONIA inside the archive")
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(root), str(target))
    shutil.rmtree(tmp, ignore_errors=True)

    for split in ("train", "val", "test"):
        n = {c: len(list((target / split / c).glob("*"))) for c in ("NORMAL", "PNEUMONIA")}
        print(f"{split:5s} {n}")
    print(f"done: {target}")


if __name__ == "__main__":
    main()
