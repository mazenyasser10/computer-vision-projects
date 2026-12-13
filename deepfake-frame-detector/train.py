"""Fine-tune an ImageNet CNN to tell real from manipulated face crops.

  python train.py --manifest data/ffpp_c23/manifest.csv --backbone efficientnet_b0 --epochs 10

Stage 1 trains only the new head for --warmup epochs (backbone frozen), stage 2 fine-tunes
everything with a lower backbone learning rate. The best checkpoint by validation AUC is
saved to <out>/best.pt.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dfd.data import CropDataset
from dfd.infer import pick_device, predict_loader
from dfd.metrics import aggregate_videos, frame_metrics, video_metrics
from dfd.model import build_model, head_parameters, save_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (for offline smoke tests)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1, help="epochs with the backbone frozen")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="head learning rate")
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0, help="cap train crops (quick runs)")
    ap.add_argument("--max-val", type=int, default=0, help="cap val crops (quick runs)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = CropDataset(args.manifest, "train", args.size, limit=args.max_train)
    val_ds = CropDataset(args.manifest, "val", args.size, limit=args.max_val)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, args.batch_size, sampler=train_ds.balanced_sampler(),
                          num_workers=args.workers, pin_memory=pin, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, args.batch_size * 2, shuffle=False, num_workers=args.workers, pin_memory=pin)
    print(f"device={device} train={len(train_ds)} (fake {sum(train_ds.labels)}) "
          f"val={len(val_ds)} (fake {sum(val_ds.labels)})")

    model = build_model(args.backbone, pretrained=not args.no_pretrained).to(device)
    head_ids = {id(p) for p in head_parameters(model, args.backbone)}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": list(head_parameters(model, args.backbone)), "lr": args.lr},
        {"params": backbone_params, "lr": args.backbone_lr},
    ], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(train_dl)))
    loss_fn = nn.BCEWithLogitsLoss()  # the sampler already balances classes
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, history = -1.0, []
    for epoch in range(args.epochs):
        frozen = epoch < args.warmup
        for p in backbone_params:
            p.requires_grad_(not frozen)
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(y)
            n += len(y)

        probs, labels, idxs = predict_loader(model, val_dl, device)
        fm = frame_metrics(labels, probs)
        groups = [val_ds.rows[i].group for i in idxs]
        vm = video_metrics(aggregate_videos(groups, labels, probs))
        rec = {"epoch": epoch + 1, "frozen_backbone": frozen, "train_loss": running / max(n, 1),
               "val_frame_acc": fm["accuracy"], "val_frame_auc": fm["auc"],
               "val_video_vote_acc": vm["majority_vote_accuracy"], "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec))
        score = fm["auc"] if fm["auc"] is not None else fm["accuracy"]
        if score > best_auc:
            best_auc = score
            save_checkpoint(out / "best.pt", model, args.backbone, args.size, {"epoch": epoch + 1, "val": rec})
        save_checkpoint(out / "last.pt", model, args.backbone, args.size, {"epoch": epoch + 1})

    (out / "history.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
    print(f"best val score {best_auc:.4f}; checkpoint at {out / 'best.pt'}")


if __name__ == "__main__":
    main()
