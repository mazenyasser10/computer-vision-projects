"""Evaluate a trained checkpoint on the held-out test split.

    python -m medscreen.evaluate --data data/chest_xray --ckpt runs/resnet18/model.pt

Writes to the checkpoint's folder:
    test_report.json        confusion matrix, precision/recall/specificity/F1, ROC-AUC, PR-AUC
                            at the validation-chosen threshold and at 0.5, plus results
                            stratified by pneumonia subtype (bacterial / viral)
    confusion_matrix.png, roc_pr_curves.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

from .data import XrayDataset, build_transforms, list_split
from .metrics import binary_report, stratified_report
from .model import load_checkpoint
from .train import get_device, predict_probs


def plot_confusion(cm, path, title):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Normal", "Pneumonia"]); ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_curves(y, prob, thr, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    fpr, tpr, _ = roc_curve(y, prob)
    axes[0].plot(fpr, tpr); axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("Sensitivity"); axes[0].set_title("ROC")
    p, r, _ = precision_recall_curve(y, prob)
    axes[1].plot(r, p); axes[1].axhline(np.mean(y), ls="--", color="grey", label="chance (prevalence)")
    pred = prob >= thr
    if pred.any():
        axes[1].scatter([(pred & (y == 1)).sum() / max((y == 1).sum(), 1)],
                        [(pred & (y == 1)).sum() / pred.sum()], color="red", zorder=3, label=f"threshold {thr:.2f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-Recall")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = get_device(args.device)
    net, ckpt = load_checkpoint(args.ckpt, device)
    thr = args.threshold if args.threshold is not None else ckpt["threshold"]
    samples = list_split(args.data, args.split)
    if not samples:
        raise SystemExit(f"no images found in {args.data/args.split}")
    loader = DataLoader(XrayDataset(samples, build_transforms(ckpt["img_size"])),
                        batch_size=args.batch_size, num_workers=args.workers)
    prob, y, idx = predict_probs(net, loader, device)
    groups = [samples[i].subtype for i in idx]

    report = {
        "split": args.split,
        "at_chosen_threshold": binary_report(y, prob, thr),
        "at_0.5": binary_report(y, prob, 0.5),
        "stratified_by_subtype": stratified_report(y, prob, groups, thr),
    }
    out = args.ckpt.parent
    (out / f"{args.split}_report.json").write_text(json.dumps(report, indent=2))
    plot_confusion(report["at_chosen_threshold"]["confusion_matrix"], out / "confusion_matrix.png",
                   f"{args.split} set, threshold {thr:.2f}")
    plot_curves(np.asarray(y), np.asarray(prob), thr, out / "roc_pr_curves.png")
    # Per-image predictions are handy for error analysis.
    with open(out / f"{args.split}_predictions.csv", "w") as f:
        f.write("path,label,subtype,prob_pneumonia\n")
        for i, p in zip(idx, prob):
            s = samples[i]
            f.write(f"{s.path},{s.label},{s.subtype},{p:.5f}\n")

    r = report["at_chosen_threshold"]
    print(json.dumps(report, indent=2))
    print(f"\nthreshold={thr:.3f}  recall={r['recall_sensitivity']:.3f}  specificity={r['specificity']:.3f}"
          f"  precision={r['precision']:.3f}  F1={r['f1']:.3f}  ROC-AUC={r.get('roc_auc', float('nan')):.3f}")


if __name__ == "__main__":
    main()
