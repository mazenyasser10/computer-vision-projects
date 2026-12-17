"""Transfer learning: frozen pretrained MobileNetV3 + new linear head.

Because the backbone is frozen, we run it once per image (plus a few
augmented copies of each training image) and train only the head on the
cached 1280-d embeddings. That makes CPU training take a few minutes.

    python train_cnn.py --aug-copies 4 --epochs 150

    # also train on real field photos (PlantDoc train split, class folders)
    python train_cnn.py --extra-train data/plantdoc_train --tag cnn_mixed

Writes models/<tag>_head.pt and results/<tag>_*.json/png (tag defaults to "cnn").
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from leafcls.classes import CLASSES, PLANTDOC_FOLDERS
from leafcls.cnn import BACKBONE, eval_tf, load_backbone, make_head, open_rgb, train_tf
from leafcls.data import list_images, load_split
from leafcls.evaluate import report


@torch.no_grad()
def embed(backbone, paths, tf, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        batch = torch.stack([tf(open_rgb(p)) for p in paths[i:i + bs]])
        out.append(backbone(batch))
        print(f"\r  embedded {min(i + bs, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--data", default="data/plantvillage")
    ap.add_argument("--plantdoc", default="data/plantdoc")
    ap.add_argument("--aug-copies", type=int, default=4,
                    help="augmented views per training image (0 = none)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-train", default=None,
                    help="extra training images in class folders, e.g. data/plantdoc_train")
    ap.add_argument("--tag", default="cnn", help="prefix for result and model file names")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    sp = load_split(args.splits, args.data)
    backbone = load_backbone()

    tr_paths, ytr = sp["train"]
    if args.extra_train:
        ex_paths, ex_y = list_images(args.extra_train)
        # PlantDoc's train and test splits share a few identical files: never train on a test image
        md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
        test_hashes = {md5(p) for p in list_images(args.plantdoc)[0]}
        keep = [i for i, p in enumerate(ex_paths) if md5(p) not in test_hashes]
        print(f"adding {len(keep)} extra training images from {args.extra_train} "
              f"({len(ex_paths) - len(keep)} duplicates of test images dropped)")
        ex_paths, ex_y = [ex_paths[i] for i in keep], np.asarray(ex_y)[keep]
        tr_paths = list(tr_paths) + list(ex_paths)
        ytr = np.concatenate([np.asarray(ytr), np.asarray(ex_y)])
    Xtr = [embed(backbone, tr_paths, eval_tf)]
    for _ in range(args.aug_copies):
        Xtr.append(embed(backbone, tr_paths, train_tf))
    Xtr = torch.cat(Xtr)
    ytr = torch.as_tensor(np.tile(ytr, args.aug_copies + 1))
    Xva, yva = embed(backbone, sp["val"][0], eval_tf), torch.as_tensor(sp["val"][1])
    Xte, yte = embed(backbone, sp["test"][0], eval_tf), sp["test"][1]

    head = make_head(Xtr.shape[1], len(CLASSES))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best = (-1.0, None, 0)
    for ep in range(args.epochs):
        head.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(head(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            va = (head(Xva).argmax(1) == yva).float().mean().item()
        if va > best[0]:
            best = (va, copy.deepcopy(head.state_dict()), ep)
        if ep % 25 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep:3d} loss={loss.item():.3f} val acc={va:.4f}")
    print(f"best val acc {best[0]:.4f} at epoch {best[2]}")
    head.load_state_dict(best[1])
    head.eval()

    with torch.no_grad():
        report(f"{args.tag}_plantvillage_test", yte, head(Xte).argmax(1).numpy())
        pd_paths, pd_y = list_images(args.plantdoc)
        if pd_paths:
            present = [CLASSES.index(c) for c in PLANTDOC_FOLDERS]
            pred = head(embed(backbone, pd_paths, eval_tf)).argmax(1).numpy()
            report(f"{args.tag}_plantdoc", pd_y, pred, labels=present)

    Path("models").mkdir(exist_ok=True)
    torch.save({"backbone": BACKBONE, "classes": CLASSES, "head": head.state_dict()},
               f"models/{args.tag}_head.pt")
    print(f"saved models/{args.tag}_head.pt")


if __name__ == "__main__":
    main()
