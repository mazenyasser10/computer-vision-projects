"""Train the screening classifier.

    python -m medscreen.train --data data/chest_xray --out runs/resnet18

Stage 1 trains only the new head on a frozen backbone. Pass
``--finetune-epochs N`` to then unfreeze the last conv block for N more
epochs at a lower learning rate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import (XrayDataset, build_transforms, class_counts, list_split,
                   stratified_split)
from .metrics import binary_report, pick_threshold
from .model import BACKBONES, build_model, save_checkpoint, trainable_parameters


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_probs(net, loader, device):
    net.eval()
    probs, labels, idx = [], [], []
    for x, y, i in loader:
        p = torch.softmax(net(x.to(device)), dim=1)[:, 1]
        probs.append(p.cpu()); labels.append(y); idx.append(i)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(idx).numpy()


def run_epochs(net, train_loader, val_loader, device, epochs, lr, loss_fn, log, stage):
    opt = torch.optim.AdamW(trainable_parameters(net), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best = (-1.0, None)
    for ep in range(1, epochs + 1):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        prob, y_val, _ = predict_probs(net, val_loader, device)
        rep = binary_report(y_val, prob, 0.5)
        # Select on PR-AUC (robust to imbalance); fall back to balanced accuracy.
        score = rep.get("pr_auc", rep["balanced_accuracy"])
        row = {"stage": stage, "epoch": ep, "train_loss": tot / max(n, 1),
               "val_pr_auc": rep.get("pr_auc"), "val_roc_auc": rep.get("roc_auc"),
               "val_bal_acc": rep["balanced_accuracy"], "sec": round(time.time() - t0, 1)}
        log.append(row)
        print(json.dumps(row))
        if score > best[0]:
            best = (score, {k: v.detach().clone() for k, v in net.state_dict().items()})
    if best[1] is not None:
        net.load_state_dict(best[1])
    return net


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="root with train/ and test/ folders")
    ap.add_argument("--out", default=Path("runs/resnet18"), type=Path)
    ap.add_argument("--backbone", default="resnet18", choices=list(BACKBONES))
    ap.add_argument("--weights", default="torchvision",
                    help="ImageNet weights: torchvision | timm-github (resnet18 only, from GitHub releases) | path to a .pth")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (only for offline smoke tests)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8, help="head-only epochs on the frozen backbone")
    ap.add_argument("--finetune-epochs", type=int, default=0, help="extra epochs with the last block unfrozen")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--imbalance", default="weighted-loss", choices=["weighted-loss", "oversample", "none"])
    ap.add_argument("--threshold-mode", default="youden", choices=["youden", "recall", "f1", "fixed"])
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = get_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    all_train = list_split(args.data, "train") + list_split(args.data, "val")
    train_s, val_s = stratified_split(all_train, args.val_frac, args.seed)
    counts = class_counts(train_s)
    print(f"device={device} train={len(train_s)} {counts} val={len(val_s)} {class_counts(val_s)}")
    if min(counts) == 0:
        raise SystemExit("Both NORMAL and PNEUMONIA images are needed in the training data.")

    train_ds = XrayDataset(train_s, build_transforms(args.img_size, train=True))
    val_ds = XrayDataset(val_s, build_transforms(args.img_size, train=False))

    # --- class imbalance handling -------------------------------------------
    sampler, weight = None, None
    if args.imbalance == "oversample":
        w_cls = [1.0 / c for c in counts]
        sampler = WeightedRandomSampler([w_cls[s.label] for s in train_s], len(train_s), replacement=True)
    elif args.imbalance == "weighted-loss":
        tot = sum(counts)
        weight = torch.tensor([tot / (2 * c) for c in counts], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin)

    log: list[dict] = []
    net = build_model(args.backbone, pretrained=False if args.no_pretrained else args.weights).to(device)
    net = run_epochs(net, train_loader, val_loader, device, args.epochs, args.lr, loss_fn, log, "head")

    if args.finetune_epochs > 0:
        block = net.layer4 if args.backbone.startswith("resnet") else net.features.denseblock4
        for p in block.parameters():
            p.requires_grad = True
        net = run_epochs(net, train_loader, val_loader, device, args.finetune_epochs,
                         args.finetune_lr, loss_fn, log, "finetune")

    # --- pick the operating threshold on validation, never on test ----------
    prob, y_val, _ = predict_probs(net, val_loader, device)
    thr = 0.5 if args.threshold_mode == "fixed" else pick_threshold(
        y_val, prob, args.threshold_mode, args.target_recall)
    val_rep = binary_report(y_val, prob, thr)
    print("validation @ chosen threshold:", json.dumps(val_rep, indent=2))

    save_checkpoint(args.out / "model.pt", net, args.backbone, args.img_size, thr,
                    {"threshold_mode": args.threshold_mode, "train_counts": counts,
                     "weights": None if args.no_pretrained else args.weights})
    (args.out / "train_log.json").write_text(json.dumps(log, indent=2))
    (args.out / "val_report.json").write_text(json.dumps(val_rep, indent=2))
    print(f"saved {args.out/'model.pt'} (threshold={thr:.3f})")


if __name__ == "__main__":
    main()
