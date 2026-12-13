"""Make a Grad-CAM figure: rows of test crops (real and fake) with heat-map overlays.

  python scripts/gradcam_panel.py --ckpt runs/exp/best.pt --manifest data/x/manifest.csv \
      --split test --n 4 --out docs/gradcam_examples.png
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfd.data import build_transforms  # noqa: E402
from dfd.explain import GradCAM, overlay  # noqa: E402
from dfd.manifest import read_manifest  # noqa: E402
from dfd.model import gradcam_layer, load_checkpoint  # noqa: E402


def label_bar(text: str, width: int, color) -> np.ndarray:
    bar = np.full((26, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bar


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=4, help="examples per class")
    ap.add_argument("--tile", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gradcam_examples.png")
    args = ap.parse_args(argv)

    model, ck = load_checkpoint(args.ckpt, "cpu")
    cam = GradCAM(model, gradcam_layer(model, ck["backbone"]))
    tf = build_transforms(ck["size"], train=False)
    root = Path(args.manifest).parent
    rows = read_manifest(args.manifest, args.split)
    rng = random.Random(args.seed)

    columns = []
    for label in (0, 1):
        for r in rng.sample([r for r in rows if r.label == label], args.n):
            bgr = cv2.imread(str(root / r.path))
            x = tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0)
            heat, p = cam(x)
            t = args.tile
            img, ov = cv2.resize(bgr, (t, t)), cv2.resize(overlay(bgr, heat), (t, t))
            truth = "fake" if label else "real"
            ok = (p >= 0.5) == bool(label)
            head = label_bar(f"{truth}  p(fake)={p:.2f}", t, (0, 128, 0) if ok else (0, 0, 200))
            columns.append(np.vstack([head, img, ov]))
    panel = np.hstack([np.pad(c, ((0, 0), (2, 2), (0, 0)), constant_values=255) for c in columns])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, panel)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
