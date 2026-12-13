"""Make a downscaled copy of the dataset so CPU training isn't bottlenecked by
decoding 2000-px JPEGs. Keeps folder layout and file names (the subtype labels
live in the names).

    python scripts/resize_dataset.py data/chest_xray data/chest_xray_256 --size 256
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def one(job):
    src, dst, size = job
    if dst.exists():
        return
    with Image.open(src) as im:
        im = im.convert("L")
        im.thumbnail((10_000, size) if im.width > im.height else (size, 10_000))  # shorter side -> size
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    jobs = [(p, args.dst / p.relative_to(args.src), args.size)
            for p in args.src.rglob("*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"}]
    with ProcessPoolExecutor() as ex:
        list(ex.map(one, jobs, chunksize=32))
    print(f"resized {len(jobs)} images -> {args.dst}")


if __name__ == "__main__":
    main()
