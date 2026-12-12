"""Transfer learning: fine-tune an ImageNet MobileNetV3 on vehicle crops.

Data layout (one or more roots, merged)::

    <root>/train/<class>/*.jpg
    <root>/val/<class>/*.jpg
    <root>/test/<class>/*.jpg      (optional)

Two stages: (1) frozen backbone, train only the new head; (2) unfreeze the last blocks and
fine-tune everything unfrozen with a 10x lower learning rate. Keeps the checkpoint with the
best validation accuracy.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from .classifier import DEFAULT_ARCH, build_model, preprocess

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_split(roots: list[Path], split: str, classes: list[str] | None = None):
    items: list[tuple[Path, str]] = []
    for r in roots:
        d = r / split
        if not d.is_dir():
            continue
        for cdir in sorted(p for p in d.iterdir() if p.is_dir()):
            items += [(p, cdir.name) for p in sorted(cdir.iterdir()) if p.suffix.lower() in IMG_EXT]
    if classes is None:
        classes = sorted({c for _, c in items})
    items = [(p, c) for p, c in items if c in classes]
    return items, classes


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Cheap augmentations that mimic a traffic camera: flips, scale/crop jitter, brightness,
    contrast, blur and JPEG-like softness. No vertical flips (vehicles are never upside down)."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
    # random crop keeping 80-100% of each side
    sx, sy = rng.uniform(0.8, 1.0), rng.uniform(0.8, 1.0)
    cw, ch = max(8, int(w * sx)), max(8, int(h * sy))
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img[y0:y0 + ch, x0:x0 + cw]
    # downscale-upscale: low resolution, like a far-away vehicle on CCTV
    if rng.random() < 0.4:
        s = rng.uniform(0.25, 0.6)
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    a, b = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.ascontiguousarray(img)


def load_images(items):
    out = []
    for p, _ in items:
        im = cv2.imread(str(p))
        if im is None:
            raise IOError(f"cannot read {p}")
        out.append(im)
    return out


def evaluate(model, imgs, labels, img_size, device, torch, batch=64):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            x = torch.from_numpy(preprocess(imgs[i:i + batch], img_size)).to(device)
            preds.append(model(x).argmax(1).cpu().numpy())
    pred = np.concatenate(preds) if preds else np.zeros(0, int)
    y = np.asarray(labels)
    return float((pred == y).mean()) if len(y) else 0.0, pred


def confusion(y, pred, n):
    cm = np.zeros((n, n), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    return cm


def set_trainable(model, n_last_blocks: int | None) -> None:
    """None = head only; k = head + last k backbone blocks + final conv."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    if n_last_blocks:
        for m in list(model.blocks)[-n_last_blocks:]:
            for p in m.parameters():
                p.requires_grad = True
        for name in ("conv_head", "bn2"):
            if hasattr(model, name):
                for p in getattr(model, name).parameters():
                    p.requires_grad = True


def train_mode(model, torch) -> None:
    """model.train(), but BatchNorm layers whose weights are frozen stay in eval mode, so the
    ImageNet running statistics are not overwritten by small batches of vehicle crops."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters(recurse=False)):
                m.eval()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m junction_counter train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="dataset root(s)")
    ap.add_argument("--out", default="runs/classifier")
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--backbone-weights", default=None,
                    help="local ImageNet checkpoint (scripts/download_backbone.py); "
                         "default: timm downloads it from the Hugging Face hub")
    ap.add_argument("--no-pretrained", action="store_true", help="train from scratch (ablation)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs-head", type=int, default=6)
    ap.add_argument("--epochs-finetune", type=int, default=10)
    ap.add_argument("--unfreeze-blocks", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=381)
    a = ap.parse_args(argv)

    import torch

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    roots = [Path(r) for r in a.data]
    tr_items, classes = list_split(roots, "train")
    va_items, _ = list_split(roots, "val", classes)
    te_items, _ = list_split(roots, "test", classes)
    print(f"classes {classes}; train {len(tr_items)}, val {len(va_items)}, test {len(te_items)}")
    cidx = {c: i for i, c in enumerate(classes)}
    tr_imgs, va_imgs, te_imgs = load_images(tr_items), load_images(va_items), load_images(te_items)
    tr_y = [cidx[c] for _, c in tr_items]
    va_y = [cidx[c] for _, c in va_items]
    te_y = [cidx[c] for _, c in te_items]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(classes), a.arch, pretrained=not a.no_pretrained,
                        weights_file=a.backbone_weights).to(device)
    # class-balanced loss: local footage will be mostly cars
    counts = np.bincount(tr_y, minlength=len(classes)).astype(np.float32)
    weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = (-1.0, None)
    history = []
    stages = [("head", None, a.epochs_head, a.lr),
              ("finetune", a.unfreeze_blocks, a.epochs_finetune, a.lr / 10)]
    if a.no_pretrained:  # from scratch: everything trainable from the start
        stages = [("scratch", 10 ** 6, a.epochs_head + a.epochs_finetune, a.lr)]
    for stage, nblocks, epochs, lr in stages:
        set_trainable(model, nblocks)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs))
        for ep in range(epochs):
            train_mode(model, torch)
            order = list(range(len(tr_imgs)))
            rng.shuffle(order)
            t0, tot, n = time.time(), 0.0, 0
            for i in range(0, len(order), a.batch):
                idx = order[i:i + a.batch]
                x = torch.from_numpy(preprocess([augment(tr_imgs[j], rng) for j in idx], a.img_size)).to(device)
                y = torch.tensor([tr_y[j] for j in idx], device=device)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
                n += len(idx)
            sched.step()
            va_acc, _ = evaluate(model, va_imgs, va_y, a.img_size, device, torch)
            history.append({"stage": stage, "epoch": ep + 1, "train_loss": round(tot / n, 4),
                            "val_acc": round(va_acc, 4), "sec": round(time.time() - t0, 1)})
            print(history[-1])
            if va_acc > best[0]:
                best = (va_acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[1])
    ck = {"arch": a.arch, "classes": classes, "img_size": a.img_size, "state_dict": best[1],
          "val_acc": best[0], "pretrained": not a.no_pretrained}
    torch.save(ck, out / "vehicle_classifier.pt")
    metrics = {"classes": classes, "best_val_acc": round(best[0], 4), "history": history}
    if te_imgs:
        te_acc, te_pred = evaluate(model, te_imgs, te_y, a.img_size, device, torch)
        cm = confusion(te_y, te_pred, len(classes))
        metrics["test_acc"] = round(te_acc, 4)
        metrics["test_confusion"] = cm.tolist()
        metrics["test_per_class_recall"] = {c: round(cm[i, i] / max(cm[i].sum(), 1), 3)
                                            for i, c in enumerate(classes)}
        print(f"test acc {te_acc:.3f}")
        print(cm)
        _plot_confusion(cm, classes, out / "confusion_test.png", te_acc)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {out / 'vehicle_classifier.pt'}")


def _plot_confusion(cm, classes, path, acc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=150)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_title(f"Test set, accuracy {acc:.1%}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
