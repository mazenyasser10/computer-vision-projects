"""Download the ShanghaiTech crowd-counting dataset into data/ShanghaiTech.

Tries the authors' official Dropbox link first. If that fails (blocked network,
expired link), falls back to a sparse git checkout of a public GitHub repository
that mirrors the dataset in the same layout.

    python scripts/download_shanghaitech.py            # parts A and B
    python scripts/download_shanghaitech.py --parts A  # only the dense part

Dataset: Zhang et al., "Single-Image Crowd Counting via Multi-Column Convolutional
Neural Network", CVPR 2016. It is provided for research use; cite the paper.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "ShanghaiTech"
OFFICIAL = ("https://www.dropbox.com/scl/fi/dkj5kulc9zj0rzesslck8/ShanghaiTech_Crowd_Counting_Dataset.zip"
            "?rlkey=ymbcj50ac04uvqn8p49j9af5f&dl=1")
MIRROR_REPO = "https://github.com/aditya06k/crowd-density-estimation"  # contains ShanghaiTech/part_{A,B}


def have(parts):
    return all((DEST / f"part_{p}" / "test_data" / "images").is_dir() for p in parts)


def try_official(parts) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "sh.zip"
        try:
            print(f"downloading {OFFICIAL[:60]}...")
            urllib.request.urlretrieve(OFFICIAL, zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(tmp)
        except Exception as e:  # noqa: BLE001
            print(f"official download failed: {e}")
            return False
        for p in parts:
            hits = [d for d in Path(tmp).rglob(f"part_{p}*") if d.is_dir()]
            if not hits:
                print(f"part_{p} not found in the archive")
                return False
            target = DEST / f"part_{p}"
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(hits[0], target)
            # the archive names test/train folders 'test_data' / 'train_data' already
    return have(parts)


def try_mirror(parts) -> bool:
    if shutil.which("git") is None:
        print("git not found; cannot use the GitHub mirror")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "mirror"
        run = lambda *a: subprocess.run(a, check=True)  # noqa: E731
        try:
            print(f"sparse-cloning {MIRROR_REPO} (about 90 MB per part)...")
            run("git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", MIRROR_REPO, str(repo))
            run("git", "-C", str(repo), "sparse-checkout", "set", "--no-cone",
                *[f"ShanghaiTech/part_{p}/" for p in parts])
            run("git", "-C", str(repo), "checkout")
        except subprocess.CalledProcessError as e:
            print(f"mirror failed: {e}")
            return False
        for p in parts:
            target = DEST / f"part_{p}"
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(repo / "ShanghaiTech" / f"part_{p}", target)
    return have(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--source", choices=["auto", "official", "mirror"], default="auto")
    args = ap.parse_args()
    if have(args.parts):
        print(f"already present in {DEST}"); return
    DEST.mkdir(parents=True, exist_ok=True)
    ok = (args.source in ("auto", "official") and try_official(args.parts)) or \
         (args.source in ("auto", "mirror") and try_mirror(args.parts))
    if not ok:
        raise SystemExit("Could not download ShanghaiTech. Get it manually from "
                         "https://github.com/desenzhou/ShanghaiTechDataset and unpack into " + str(DEST))
    for p in args.parts:
        n = len(list((DEST / f"part_{p}").rglob("*.jpg")))
        print(f"part_{p}: {n} images")


if __name__ == "__main__":
    main()
