#!/usr/bin/env python3
"""Generate a synthetic panorama test set with known ground truth.

A wide textured scene is cut into N overlapping views (default 40% overlap),
each with a small random perspective tilt and brightness change, then saved
under shuffled file names, so the stitcher must work out the order itself.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_scene(w=2600, h=700, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.random((h // 8, w // 8, 3)).astype(np.float32)
    scene = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * 120 + 60
    scene = scene.astype(np.uint8)
    for _ in range(400):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.circle(scene, (x, y), int(rng.integers(5, 40)), c, -1)
        elif kind == 1:
            cv2.rectangle(scene, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 80))), c, -1)
        else:
            cv2.putText(scene, chr(int(rng.integers(65, 91))), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        float(rng.uniform(0.8, 2.5)), c, 2)
    return scene


def make_views(scene, n=5, overlap=0.4, view_h=None, seed=0):
    rng = np.random.default_rng(seed)
    h, w = scene.shape[:2]
    view_h = view_h or int(h * 0.85)
    vw = int(w / (n - (n - 1) * overlap))
    step = int(vw * (1 - overlap))
    views = []
    for i in range(n):
        x0, y0 = i * step, (h - view_h) // 2 + int(rng.integers(-15, 16))
        x0 = min(x0, w - vw)
        src = np.float32([[x0, y0], [x0 + vw, y0], [x0 + vw, y0 + view_h], [x0, y0 + view_h]])
        jitter = rng.uniform(-0.03, 0.03, (4, 2)) * [vw, view_h]
        dst = np.float32([[0, 0], [vw, 0], [vw, view_h], [0, view_h]]) + jitter.astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        v = cv2.warpPerspective(scene, M, (vw, view_h), borderMode=cv2.BORDER_REFLECT)
        v = cv2.convertScaleAbs(v, alpha=float(rng.uniform(0.9, 1.1)), beta=float(rng.uniform(-10, 10)))
        views.append(v)
    return views


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--overlap", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    views = make_views(make_scene(seed=a.seed), a.n, a.overlap, seed=a.seed)
    perm = np.random.default_rng(a.seed + 1).permutation(a.n)
    truth = {}
    for true_pos, k in enumerate(perm):
        name = f"view_{chr(97 + k)}.png"  # shuffled names: true order is NOT alphabetical
        cv2.imwrite(str(out / name), views[true_pos])
        truth[name] = true_pos
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {a.n} views to {out}; true left-to-right order in ground_truth.json")


if __name__ == "__main__":
    main()
