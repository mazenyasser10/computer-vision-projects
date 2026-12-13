"""Classify images and save occlusion maps.

    python -m medscreen.predict --ckpt runs/resnet18/model.pt samples/*.jpg --out runs/resnet18/demo

For each image prints P(pneumonia) and the screening decision, and saves a
side-by-side figure: input | occlusion map | overlay.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import build_transforms, load_image
from .model import load_checkpoint
from .occlusion import occlusion_map, overlay
from .train import get_device


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/demo"))
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--no-occlusion", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = get_device(args.device)
    net, ckpt = load_checkpoint(args.ckpt, device)
    tf = build_transforms(ckpt["img_size"])
    thr = ckpt["threshold"]
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"{'image':40s} P(pneumonia)  decision (threshold {thr:.2f})")
    for path in args.images:
        x = tf(load_image(path))
        with torch.no_grad():
            p = torch.softmax(net(x[None].to(device)), 1)[0, 1].item()
        decision = "REFER (abnormal)" if p >= thr else "normal"
        print(f"{path.name:40s} {p:12.3f}  {decision}")
        if args.no_occlusion:
            continue
        heat = occlusion_map(net, x, target=1, patch=args.patch, stride=args.stride)
        # Undo normalisation for display.
        gray = x[0].numpy() * 0.229 + 0.485
        fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
        ax[0].imshow(gray, cmap="gray"); ax[0].set_title(path.name, fontsize=8)
        lim = max(abs(heat).max(), 1e-6)
        im = ax[1].imshow(heat, cmap="RdBu_r", vmin=-lim, vmax=lim); ax[1].set_title("occlusion: drop in P(pneumonia)", fontsize=8)
        fig.colorbar(im, ax=ax[1], fraction=0.046)
        ax[2].imshow(overlay(gray, heat)); ax[2].set_title(f"P={p:.2f} -> {decision}", fontsize=8)
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(args.out / f"{path.stem}_occlusion.png", dpi=130)
        plt.close(fig)
    print(f"figures saved to {args.out}")


if __name__ == "__main__":
    main()
