"""Evaluate the counter on a folder of images with ground-truth JSON files.

Each image `name.jpg` needs `name.json` next to it:
    {"coins": [{"x": 412, "y": 300, "denomination": "50 PT"}, ...], "total_egp": 3.75}
(px_per_mm in the JSON is optional and ignored; calibration comes from the marker.)

Compares size-only binning (the brief's baseline) against size + colour (stretch goal).

    python evaluate.py data/synthetic
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from coin_counter.denominations import EGYPTIAN_COINS
from coin_counter.pipeline import CoinCounter


def match(pred, truth, max_dist):
    """Greedy nearest-centre matching. Returns list of (pred_idx, truth_idx)."""
    pairs = sorted(
        (np.hypot(p.x - t["x"], p.y - t["y"]), i, j)
        for i, p in enumerate(pred) for j, t in enumerate(truth)
    )
    used_p, used_t, out = set(), set(), []
    for d, i, j in pairs:
        if d > max_dist:
            break
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j))
    return out


def evaluate(folder: Path, use_color: bool, marker_mm: float):
    counter = CoinCounter(marker_side_mm=marker_mm, use_color=use_color)
    names = [d.name for d in EGYPTIAN_COINS]
    confusion = defaultdict(int)
    tp = fp = fn = 0
    exact_total = n_images = 0
    abs_err = []
    for gt_path in sorted(folder.glob("*.json")):
        img_path = next((gt_path.with_suffix(e) for e in (".jpg", ".png", ".jpeg") if gt_path.with_suffix(e).exists()), None)
        if img_path is None:
            continue
        gt = json.loads(gt_path.read_text())
        img = cv2.imread(str(img_path))
        res = counter.count(img)
        min_r = min(d.diameter_mm for d in EGYPTIAN_COINS) * res.px_per_mm / 2
        pairs = match(res.coins, gt["coins"], 0.5 * min_r)
        tp += len(pairs)
        fp += len(res.coins) - len(pairs)
        fn += len(gt["coins"]) - len(pairs)
        for i, j in pairs:
            pred = res.coins[i].denomination.name if res.coins[i].denomination else "?"
            confusion[(gt["coins"][j]["denomination"], pred)] += 1
        n_images += 1
        exact_total += abs(res.total_egp - gt["total_egp"]) < 1e-6
        abs_err.append(abs(res.total_egp - gt["total_egp"]))

    correct = sum(v for (t, p), v in confusion.items() if t == p)
    print(f"\n=== {'size + colour' if use_color else 'size only'} ({n_images} images) ===")
    print(f"detection: precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(tp + fn, 1):.3f}")
    print(f"denomination accuracy (matched coins): {correct / max(tp, 1):.3f}")
    print(f"images with exact total: {exact_total}/{n_images}, mean |total error| {np.mean(abs_err):.2f} EGP")
    print("confusion (rows = truth, cols = predicted):")
    cols = names + ["?"]
    print(" " * 8 + "".join(f"{c:>8}" for c in cols))
    for t in names:
        print(f"{t:>8}" + "".join(f"{confusion[(t, p)]:>8}" for p in cols))
    return correct / max(tp, 1), tp / max(tp + fn, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--marker-mm", type=float, default=40.0)
    args = ap.parse_args()
    for use_color in (False, True):
        evaluate(Path(args.folder), use_color, args.marker_mm)


if __name__ == "__main__":
    main()
