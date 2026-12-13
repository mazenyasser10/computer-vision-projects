"""Train a character classifier.

Examples
  # from scratch on AHCD
  python scripts/train.py --data ahcd --out runs/ahcd_scratch.pt
  # transfer: pretrain on Hijja, then fine-tune on AHCD
  python scripts/train.py --data hijja --out runs/hijja.pt
  python scripts/train.py --data ahcd --init runs/hijja.pt --lr 3e-4 --out runs/ahcd_from_hijja.pt
  # ImageNet transfer learning (needs internet access to download.pytorch.org once)
  python scripts/train.py --data ahcd --arch resnet18 --imagenet --out runs/ahcd_resnet18_imagenet.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabic_ocr import data, model as M  # noqa: E402


def evaluate(net, loader, device):
    net.eval()
    preds, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(net(x.to(device)).argmax(1).cpu())
            ys.append(y)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    return float((p == y).mean()), p, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["ahcd"], choices=["ahcd", "hijja"])
    ap.add_argument("--arch", default="smallcnn", choices=["smallcnn", "resnet18"])
    ap.add_argument("--imagenet", action="store_true", help="start resnet18 from ImageNet weights")
    ap.add_argument("--init", help="checkpoint to fine-tune from (e.g. a Hijja-trained model)")
    ap.add_argument("--freeze-epochs", type=int, default=0, help="train only the head for this many epochs first")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    xtr, ytr, xte, yte = data.load(a.data)
    idx = np.random.permutation(len(ytr))
    nval = int(a.val_frac * len(ytr))
    va, tr = idx[:nval], idx[nval:]
    dl_tr = DataLoader(data.CharDataset(xtr[tr], ytr[tr], augment=True), a.bs, shuffle=True, num_workers=2)
    dl_va = DataLoader(data.CharDataset(xtr[va], ytr[va]), 512)
    dl_te = DataLoader(data.CharDataset(xte, yte), 512)

    if a.init:
        net, ck = M.load(a.init)
        arch = ck["arch"]
    else:
        net, arch = M.build(a.arch, pretrained=a.imagenet), a.arch
    net.to(device)

    head = net.head if arch == "smallcnn" else net.fc
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl_tr))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best, hist = -1.0, []
    for ep in range(a.epochs):
        frozen = ep < a.freeze_epochs
        for p in net.parameters():
            p.requires_grad = not frozen
        for p in head.parameters():
            p.requires_grad = True
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        va_acc, _, _ = evaluate(net, dl_va, device)
        hist.append({"epoch": ep + 1, "loss": tot / n, "val_acc": va_acc, "sec": time.time() - t0})
        print(f"ep {ep + 1:2d} loss {tot / n:.4f} val {va_acc:.4f} {'(head only) ' if frozen else ''}{time.time() - t0:.0f}s", flush=True)
        if va_acc > best:
            best = va_acc
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            M.save(net, arch, a.out, data=a.data, val_acc=va_acc, epoch=ep + 1)

    net, _ = M.load(a.out, device)
    te_acc, _, _ = evaluate(net, dl_te, device)
    print(f"best val {best:.4f}  test ({'+'.join(a.data)}) {te_acc:.4f}")
    Path(a.out).with_suffix(".json").write_text(json.dumps(
        {"args": vars(a), "best_val": best, "test_acc": te_acc, "history": hist}, indent=2))


if __name__ == "__main__":
    main()
