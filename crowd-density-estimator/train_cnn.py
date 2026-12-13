"""Train the lightweight CNN density regressor on ShanghaiTech.

    python train_cnn.py --part A --epochs 60
    python train_cnn.py --part A --model mobilenet --epochs 40   # pretrained backbone

10% of the training images are held out for model selection; the test split is
only used once, at the end, by evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from crowd.data import block_sum, list_split, load_sample
from crowd.model import DENSITY_SCALE, OUTPUT_STRIDE, build_model, predict_density, to_tensor

ROOT = Path(__file__).resolve().parent


class CropDataset(Dataset):
    def __init__(self, samples, crop=256, crops_per_image=4, part="A"):
        self.items = []
        for img_p, gt_p in samples:
            img, _, dens = load_sample(img_p, gt_p, part, cache_dir=ROOT / "data" / "cache")
            self.items.append((img, dens))
        self.crop, self.k = crop, crops_per_image

    def __len__(self):
        return len(self.items) * self.k

    def __getitem__(self, i):
        img, dens = self.items[i // self.k]
        c = self.crop
        h, w = img.shape[:2]
        if h < c or w < c:  # pad small images with zeros (zero density)
            ph, pw = max(0, c - h), max(0, c - w)
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            dens = cv2.copyMakeBorder(dens, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            h, w = img.shape[:2]
        y, x = random.randint(0, h - c), random.randint(0, w - c)
        im, d = img[y:y + c, x:x + c], dens[y:y + c, x:x + c]
        if random.random() < 0.5:
            im, d = im[:, ::-1], d[:, ::-1]
        if random.random() < 0.2:  # some ShanghaiTech images are grayscale
            g = cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2GRAY)
            im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        x_t = to_tensor(np.ascontiguousarray(im))[0]
        y_t = torch.from_numpy(block_sum(np.ascontiguousarray(d), OUTPUT_STRIDE) * DENSITY_SCALE)[None]
        return x_t, y_t


def evaluate_counts(model, samples, part):
    errs = []
    for img_p, gt_p in samples:
        img, pts, _ = load_sample(img_p, gt_p, part, cache_dir=ROOT / "data" / "cache")
        errs.append(predict_density(model, img).sum() - len(pts))
    errs = np.array(errs)
    return float(np.abs(errs).mean()), float(np.sqrt((errs ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A", choices=["A", "B"])
    ap.add_argument("--model", default="light", choices=["light", "mobilenet"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--crops-per-image", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "cnn"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    samples = list_split(part=args.part, split="train")
    random.Random(args.seed).shuffle(samples)
    n_val = max(1, len(samples) // 10)
    val, train = samples[:n_val], samples[n_val:]
    print(f"train {len(train)} / val {len(val)} images; loading + building density maps...")
    loader = DataLoader(CropDataset(train, args.crop, args.crops_per_image, part=args.part), batch_size=args.batch,
                        shuffle=True, num_workers=0, drop_last=True)

    model = build_model(args.model).to(device)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {device}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, history = float("inf"), []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = torch.nn.functional.mse_loss(pred, y, reduction="sum") / x.shape[0]
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        rec = {"epoch": ep, "loss": tot / len(loader), "sec": round(time.time() - t0, 1)}
        if ep % args.val_every == 0 or ep == args.epochs:
            model.cpu()
            rec["val_mae"], rec["val_rmse"] = evaluate_counts(model, val, args.part)
            model.to(device)
            if rec["val_mae"] < best:
                best = rec["val_mae"]
                torch.save({"model": args.model, "state_dict": model.state_dict(), "part": args.part,
                            "epoch": ep, "val_mae": best}, out / f"{args.model}_part{args.part}.pt")
                rec["saved"] = True
        history.append(rec); print(json.dumps(rec), flush=True)
    (out / f"{args.model}_part{args.part}_history.json").write_text(json.dumps(history, indent=1))
    print(f"best val MAE {best:.1f}; weights in {out}")


if __name__ == "__main__":
    main()
