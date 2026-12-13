"""Turn a raw dataset into face crops + manifest.csv.

Three layouts are supported:

  ff++           FaceForensics++ as laid out by its official download script
                 (original_sequences/youtube/<c>/videos, manipulated_sequences/<Method>/<c>/videos)
  videos         any folder with real/ and fake/ subfolders of videos (Celeb-DF, DFDC subsets,
                 your own clips). Split is done per video.
  openforensics  OpenForensics images + its COCO-style *_poly.json annotations
                 (open, CC BY 4.0; used for the first run)

Examples
  python scripts/prepare_data.py ff++ --root /data/FF++ --out data/ffpp_c23 --compression c23
  python scripts/prepare_data.py videos --root /data/celebdf --out data/celebdf
  python scripts/prepare_data.py openforensics --root /data/OpenForensics --out data/openforensics
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfd.faces import Box, FaceDetector, center_crop, crop_face  # noqa: E402
from dfd.manifest import Row, write_manifest  # noqa: E402
from dfd.video import list_videos, sample_frames  # noqa: E402

FFPP_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
FFPP_SPLITS_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"


def crops_from_video(video: Path, out_dir: Path, rel_root: Path, detector: FaceDetector | None,
                     frames: int, margin: float, size: int) -> list[str]:
    """Save the largest face of ``frames`` evenly spaced frames. Returns crop paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, frame in sample_frames(video, frames):
        if detector is None:
            crop = center_crop(frame, size)
        else:
            boxes = detector.detect(frame)
            if not boxes:
                continue
            crop = crop_face(frame, boxes[0], margin, size)
        p = out_dir / f"f{idx:05d}.png"
        cv2.imwrite(str(p), crop)
        saved.append(str(p.relative_to(rel_root)))
    return saved


def split_groups(groups: list[str], val: float, test: float, seed: int) -> dict[str, str]:
    g = sorted(set(groups))
    random.Random(seed).shuffle(g)
    n_test, n_val = int(len(g) * test), int(len(g) * val)
    out = {k: "test" for k in g[:n_test]}
    out.update({k: "val" for k in g[n_test:n_test + n_val]})
    out.update({k: "train" for k in g[n_test + n_val:]})
    return out


def load_ffpp_splits(splits_dir: str | None) -> dict[str, str]:
    """Map each real video id ('000') to its official split."""
    id2split = {}
    for name in ("train", "val", "test"):
        if splits_dir:
            pairs = json.loads((Path(splits_dir) / f"{name}.json").read_text())
        else:
            with urllib.request.urlopen(FFPP_SPLITS_URL.format(name), timeout=30) as r:
                pairs = json.loads(r.read())
        for a, b in pairs:
            id2split[a] = id2split[b] = name
    return id2split


def prep_ffpp(args, detector) -> list[Row]:
    root, out = Path(args.root), Path(args.out)
    id2split = load_ffpp_splits(args.splits_dir)
    jobs = []  # (video, label, source)
    real_dir = root / "original_sequences" / "youtube" / args.compression / "videos"
    jobs += [(v, 0, "real") for v in list_videos(real_dir)]
    for m in args.methods:
        mdir = root / "manipulated_sequences" / m / args.compression / "videos"
        if not mdir.exists():
            print(f"skip {m}: {mdir} not found")
            continue
        jobs += [(v, 1, m) for v in list_videos(mdir)]
    if not jobs:
        sys.exit(f"no videos found under {root}")
    rows = []
    for video, label, source in tqdm(jobs, desc="ff++"):
        vid = video.stem                      # '000' or '000_003' (target_source)
        split = id2split.get(vid.split("_")[0])
        if split is None:
            continue
        group = f"{source}/{vid}"
        frames = args.frames
        if label == 1 and args.balance:
            frames = max(1, args.frames // len(args.methods))
        for p in crops_from_video(video, out / "crops" / source / vid, out, detector,
                                  frames, args.margin, args.size):
            rows.append(Row(p, label, group, source, split))
    return rows


def prep_videos(args, detector) -> list[Row]:
    root, out = Path(args.root), Path(args.out)
    jobs = [(v, 0, "real") for v in list_videos(root / "real")]
    jobs += [(v, 1, "fake") for v in list_videos(root / "fake")]
    if not jobs:
        sys.exit(f"expected {root}/real and {root}/fake with videos inside")
    groups = [f"{s}/{v.relative_to(root / s).with_suffix('')}" for v, _, s in jobs]
    # split real and fake videos separately so every split gets both classes.
    # NOTE: if your real and fake videos share identities (Celeb-DF, DFDC), split by
    # identity instead, or the model can memorise faces rather than artefacts.
    g2split = {}
    for lab in (0, 1):
        g2split.update(split_groups([g for g, (_, y, _) in zip(groups, jobs) if y == lab],
                                    args.val, args.test, args.seed))
    rows = []
    for (video, label, source), group in tqdm(list(zip(jobs, groups)), desc="videos"):
        for p in crops_from_video(video, out / "crops" / group, out, detector,
                                  args.frames, args.margin, args.size):
            rows.append(Row(p, label, group, source, g2split[group]))
    return rows


def prep_openforensics(args, _detector) -> list[Row]:
    """OpenForensics ships per-face boxes and Real/Fake categories, so no detector is needed.

    GUESS: annotations are COCO-style (images / annotations / categories with names
    'Real' and 'Fake'). Check one json with `head -c 2000 Val_poly.json` and adjust
    `category_to_label` if the names differ.
    """
    root, out = Path(args.root), Path(args.out)
    split_names = {"Train": "train", "Val": "val", "Test-Dev": "test"}
    rows = []
    for folder, split in split_names.items():
        ann_file = root / f"{folder}_poly.json"
        if not ann_file.exists():
            print(f"skip {folder}: {ann_file} not found")
            continue
        coco = json.loads(ann_file.read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        category_to_label = {cid: int("fake" in name.lower()) for cid, name in cats.items()}
        images = {im["id"]: im for im in coco["images"]}
        by_img = defaultdict(list)
        for a in coco["annotations"]:
            by_img[a["image_id"]].append(a)
        # keep only images that were actually downloaded/unzipped (you may have only some parts)
        img_ids = [i for i in by_img if _find_image(root, folder, images[i]["file_name"])]
        print(f"{folder}: {len(img_ids)} of {len(by_img)} annotated images found on disk")
        if args.max_images:
            random.Random(args.seed).shuffle(img_ids)
            img_ids = img_ids[:args.max_images]
        for img_id in tqdm(img_ids, desc=f"openforensics {folder}"):
            im = images[img_id]
            img_path = _find_image(root, folder, im["file_name"])
            bgr = cv2.imread(str(img_path)) if img_path else None
            if bgr is None:
                continue
            stem = Path(im["file_name"]).stem
            for k, a in enumerate(by_img[img_id]):
                x, y, w, h = (int(round(v)) for v in a["bbox"])
                if min(w, h) < args.min_face:
                    continue
                label = category_to_label[a["category_id"]]
                crop = crop_face(bgr, Box(x, y, w, h), args.margin, args.size)
                rel = Path("crops") / folder / f"{stem}_{k}.png"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), crop)
                # each image mixes real and fake faces, so the "video" group is image+label
                rows.append(Row(str(rel), label, f"{folder}/{stem}/{label}",
                                "fake" if label else "real", split))
    return rows


def _find_image(root: Path, folder: str, file_name: str) -> Path | None:
    for cand in (root / file_name, root / folder / file_name, root / folder / Path(file_name).name):
        if cand.exists():
            return cand
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout", choices=["ff++", "videos", "openforensics"])
    ap.add_argument("--root", required=True, help="raw dataset folder")
    ap.add_argument("--out", required=True, help="output folder for crops/ and manifest.csv")
    ap.add_argument("--detector", default="yunet", choices=["yunet", "haar", "none"])
    ap.add_argument("--frames", type=int, default=32, help="frames sampled per video")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=float, default=0.15, help="videos layout: val fraction")
    ap.add_argument("--test", type=float, default=0.15, help="videos layout: test fraction")
    ap.add_argument("--compression", default="c23", help="ff++: raw, c23 or c40")
    ap.add_argument("--methods", nargs="+", default=FFPP_METHODS[:4], help="ff++ manipulation methods")
    ap.add_argument("--splits-dir", help="ff++: folder with official train/val/test.json "
                                         "(downloaded from the FF++ GitHub repo if omitted)")
    ap.add_argument("--balance", action="store_true",
                    help="ff++: sample fewer frames per fake video so real/fake crops are balanced")
    ap.add_argument("--max-images", type=int, default=0, help="openforensics: cap images per split")
    ap.add_argument("--min-face", type=int, default=32, help="openforensics: skip smaller faces")
    args = ap.parse_args(argv)

    detector = None if args.detector == "none" or args.layout == "openforensics" \
        else FaceDetector(args.detector)
    fn = {"ff++": prep_ffpp, "videos": prep_videos, "openforensics": prep_openforensics}[args.layout]
    rows = fn(args, detector)
    write_manifest(rows, Path(args.out) / "manifest.csv")
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        counts[r.split][r.label] += 1
    for s, (real, fake) in sorted(counts.items()):
        print(f"{s:5s}: {real} real crops, {fake} fake crops")
    print(f"wrote {Path(args.out) / 'manifest.csv'}")


if __name__ == "__main__":
    main()
