#!/usr/bin/env python3
"""Build a labelled vehicle-crop dataset (bus / car / motorcycle / truck) from Open Images.

* Annotations: Open Images V5 bounding boxes (validation + test splits), CC BY 4.0, Google.
* Images: Flickr photos listed by Open Images, each under CC BY 2.0. The author, licence and
  original page of every photo used are written to ``attribution.csv``.
* Hosts: storage.googleapis.com (annotation CSVs) and open-images-dataset.s3.amazonaws.com
  (images), the official Open Images mirrors.

Selection is deterministic (fixed seed): N photos per class, one box per photo (its largest
unoccluded, non-truncated box of that class), split by photo into train / val / test.

    python scripts/download_openimages_crops.py --per-class 200 --out data/openimages
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

META = {
    "validation": ("https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
                   "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"),
    "test": ("https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
             "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv"),
}
IMG_URL = "https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg"
CLASSES = {"/m/01bjv": "bus", "/m/0k4j": "car", "/m/04_sv": "motorcycle", "/m/07r04": "truck"}
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def fetch(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cv-course-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    tmp.rename(dst)
    return dst


def candidates(meta_dir: Path, min_rel_area: float) -> dict[str, list[dict]]:
    """Per class, the best box of each photo that passes the quality filters."""
    best: dict[tuple[str, str], dict] = {}
    for subset, (bbox_url, _) in META.items():
        path = fetch(bbox_url, meta_dir / Path(bbox_url).name)
        print(f"reading {path.name} ...", file=sys.stderr)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                cls = CLASSES.get(r["LabelName"])
                if cls is None:
                    continue
                if "1" in (r["IsGroupOf"], r["IsDepiction"], r["IsInside"], r["IsTruncated"]):
                    continue
                x0, x1 = float(r["XMin"]), float(r["XMax"])
                y0, y1 = float(r["YMin"]), float(r["YMax"])
                area = (x1 - x0) * (y1 - y0)
                if area < min_rel_area:
                    continue
                key = (cls, r["ImageID"])
                occl = r["IsOccluded"] == "1"
                # Prefer unoccluded boxes, then larger ones.
                rank = (not occl, area)
                if key not in best or rank > best[key]["rank"]:
                    best[key] = {"cls": cls, "image_id": r["ImageID"], "subset": subset,
                                 "box": (x0, y0, x1, y1), "rank": rank}
    out: dict[str, list[dict]] = defaultdict(list)
    for (cls, _), b in sorted(best.items()):
        out[cls].append(b)
    return out


def image_info(meta_dir: Path, ids: set[str]) -> dict[str, dict]:
    info = {}
    for _, info_url in META.values():
        path = fetch(info_url, meta_dir / Path(info_url).name)
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["ImageID"] in ids:
                    info[r["ImageID"]] = r
    return info


def crop_and_save(item: dict, img_dir: Path, out_dir: Path, pad: float, min_side: int) -> dict | None:
    import cv2

    url = IMG_URL.format(subset=item["subset"], image_id=item["image_id"])
    try:
        p = fetch(url, img_dir / f"{item['image_id']}.jpg")
    except Exception as e:  # network hiccup or missing photo: skip it
        print(f"skip {item['image_id']}: {e}", file=sys.stderr)
        return None
    img = cv2.imread(str(p))
    if img is None:
        return None
    H, W = img.shape[:2]
    x0, y0, x1, y1 = item["box"]
    bw, bh = (x1 - x0) * W, (y1 - y0) * H
    if min(bw, bh) < min_side:
        return None
    px, py = pad * bw, pad * bh
    X0, Y0 = int(max(0, x0 * W - px)), int(max(0, y0 * H - py))
    X1, Y1 = int(min(W, x1 * W + px)), int(min(H, y1 * H + py))
    crop = img[Y0:Y1, X0:X1]
    # Keep crops small: the classifier works at 160 px anyway.
    s = 256 / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dst = out_dir / item["split"] / item["cls"] / f"{item['image_id']}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return item


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/openimages")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--min-rel-area", type=float, default=0.01)
    ap.add_argument("--min-side", type=int, default=48, help="min box side in px")
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=381)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--keep-images", action="store_true", help="keep the full photos")
    a = ap.parse_args()

    out = Path(a.out)
    meta_dir, img_dir, crop_dir = out / "meta", out / "images", out / "crops"
    cands = candidates(meta_dir, a.min_rel_area)
    rng = random.Random(a.seed)
    chosen: list[dict] = []
    seen: set[str] = set()
    for cls in sorted(cands):
        pool = [c for c in cands[cls] if c["image_id"] not in seen]
        rng.shuffle(pool)
        # Over-sample by 30%: some photos are too small or gone; trimmed to N below.
        take = pool[: int(a.per_class * 1.3)]
        seen.update(c["image_id"] for c in take)
        print(f"{cls}: {len(cands[cls])} candidate photos, trying {len(take)}", file=sys.stderr)
        chosen += take
    info = image_info(meta_dir, {c["image_id"] for c in chosen})
    # Photos that need rotating are skipped: their boxes are in the rotated frame.
    chosen = [c for c in chosen
              if info.get(c["image_id"], {}).get("Rotation", "") in ("", "0", "0.0")]

    # Split assignment is done per class after shuffling, so it is stable for a given seed.
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for c in chosen:
        by_cls[c["cls"]].append(c)
    for c in chosen:
        c["split"] = "_pending"
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda c: crop_and_save(c, img_dir, crop_dir / "_all", a.pad, a.min_side), chosen))
    tmp = [r for r in results if r]
    kept: list[dict] = []
    for cls in sorted(by_cls):
        ok = [c for c in tmp if c["cls"] == cls][: a.per_class]
        n = len(ok)
        n_tr, n_va = round(n * SPLITS[0][1]), round(n * SPLITS[1][1])
        for i, c in enumerate(ok):
            c["split"] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
            src = crop_dir / "_all" / "_pending" / cls / f"{c['image_id']}.jpg"
            dst = crop_dir / c["split"] / cls / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            kept.append(c)
    # leftovers from over-sampling
    for p in (crop_dir / "_all").rglob("*.jpg"):
        p.unlink()
    for d in sorted((crop_dir / "_all").rglob("*"), reverse=True):
        d.rmdir()
    (crop_dir / "_all").rmdir()
    if not a.keep_images:
        for p in img_dir.glob("*.jpg"):
            p.unlink()

    with open(out / "attribution.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "split", "image_id", "author", "license", "original_page", "title"])
        for c in kept:
            r = info.get(c["image_id"], {})
            w.writerow([f"crops/{c['split']}/{c['cls']}/{c['image_id']}.jpg", c["cls"], c["split"],
                        c["image_id"], r.get("Author", ""), r.get("License", ""),
                        r.get("OriginalLandingURL", ""), r.get("Title", "")])
    counts = defaultdict(lambda: defaultdict(int))
    for c in kept:
        counts[c["split"]][c["cls"]] += 1
    for s in ("train", "val", "test"):
        print(s, dict(sorted(counts[s].items())))
    print(f"crops in {crop_dir}, attribution in {out / 'attribution.csv'}")


if __name__ == "__main__":
    main()
