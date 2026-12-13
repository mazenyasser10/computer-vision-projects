"""Build test scenes from real coin photos (semi-real data).

Single-coin photos from Wikimedia Commons have no scale and no marker, so they
cannot test the full pipeline on their own. This script cuts every labelled
coin out of the downloaded photos, then pastes the real crops into overhead
scenes at their true diameters with a printed marker, shadows, lighting and
noise (the same scene model as make_synthetic.py). Ground truth JSON is written
next to each image, so evaluate.py works unchanged.

    python tools/download_real_samples.py
    python tools/make_real_composites.py --n 40 --calib-error 0.06
    python evaluate.py data/real_composites
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from coin_counter.denominations import EGYPTIAN_COINS  # noqa: E402
from coin_counter.pipeline import CoinCounter  # noqa: E402
from make_synthetic import make_image  # noqa: E402


def extract_coins(image_bgr: np.ndarray, labels: list[str]) -> list[tuple[str, np.ndarray]] | None:
    """Detect the coins in a photo and pair them, left to right, with labels."""
    circles = CoinCounter().detect_circles_unscaled(image_bgr)
    if len(circles) != len(labels):
        return None
    circles = sorted(circles, key=lambda c: (c[0], c[1]))
    out = []
    pad = int(max(c[2] for c in circles)) + 2
    padded = cv2.copyMakeBorder(image_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for (x, y, r), label in zip(circles, labels):
        if label is None:
            continue
        r_in = r * 0.98  # stay inside the rim so no background leaks in
        x0, y0 = int(round(x - r_in)) + pad, int(round(y - r_in)) + pad
        size = int(round(2 * r_in))
        out.append((label, padded[y0:y0 + size, x0:x0 + size].copy()))
    return out


def build_bank(manifest: list[dict], folder: Path) -> dict[str, list[np.ndarray]]:
    bank: dict[str, list[np.ndarray]] = {}
    for item in manifest:
        labels = item.get("coins")
        path = folder / item["file"]
        if not labels or not path.exists():
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        coins = extract_coins(img, labels)
        if coins is None:
            print(f"skip {item['file']}: coin count does not match its labels")
            continue
        for label, crop in coins:
            bank.setdefault(label, []).append(crop)
    return bank


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "samples" / "real_manifest.json"))
    ap.add_argument("--images", default=str(ROOT / "data" / "real_web"))
    ap.add_argument("--out", default=str(ROOT / "data" / "real_composites"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib-error", type=float, default=0.0)
    ap.add_argument("--fill-synthetic", action="store_true",
                    help="also use drawn coins for denominations that have no real photo")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    bank = build_bank(manifest, Path(args.images))
    print("real coin crops:", {k: len(v) for k, v in bank.items()})
    denoms = EGYPTIAN_COINS if args.fill_synthetic else tuple(d for d in EGYPTIAN_COINS if d.name in bank)
    if not bank:
        sys.exit("no labelled coins found; run tools/download_real_samples.py first")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        img, gt = make_image(rng, calib_error=args.calib_error, coin_bank=bank, denominations=denoms)
        cv2.imwrite(str(out / f"real_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / f"real_{i:03d}.json").write_text(json.dumps(gt, indent=2))
    print(f"Wrote {args.n} scenes with {', '.join(d.name for d in denoms)} to {out}")


if __name__ == "__main__":
    main()
