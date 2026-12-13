"""Evaluate a checkpoint on a manifest split: frame-level and video-level (majority vote).

  python evaluate.py --ckpt runs/exp/best.pt --manifest data/ffpp_c23/manifest.csv --split test

Writes metrics.json, per_video.csv and roc.png into --out (default: next to the checkpoint).
Metrics are also broken down by manipulation method (the manifest's 'source' column).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from dfd.data import CropDataset
from dfd.infer import pick_device, predict_loader
from dfd.metrics import aggregate_videos, frame_metrics, video_metrics
from dfd.model import load_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, ck = load_checkpoint(args.ckpt, device)
    ds = CropDataset(args.manifest, args.split, ck["size"], train=False)
    dl = DataLoader(ds, args.batch_size, shuffle=False, num_workers=args.workers)
    probs, labels, idxs = predict_loader(model, dl, device)
    rows = [ds.rows[i] for i in idxs]
    groups = [r.group for r in rows]

    videos = aggregate_videos(groups, labels, probs, args.threshold)
    result = {
        "checkpoint": str(args.ckpt), "split": args.split, "threshold": args.threshold,
        "frame": frame_metrics(labels, probs, args.threshold),
        "video": video_metrics(videos, args.threshold),
        "per_source": {},
    }
    # per manipulation method: that method's fakes against all reals
    sources = sorted({r.source for r in rows if r.label == 1})
    real_mask = np.array([r.label == 0 for r in rows])
    group_source = {r.group: r.source for r in rows}
    for s in sources:
        m = real_mask | np.array([r.source == s for r in rows])
        vs = {g: v for g, v in videos.items() if v["label"] == 0 or group_source[g] == s}
        result["per_source"][s] = {"frame": frame_metrics(labels[m], probs[m], args.threshold),
                                   "video": video_metrics(vs, args.threshold)}

    out = Path(args.out) if args.out else Path(args.ckpt).parent / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    with (out / "per_video.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "vote", "vote_frac", "mean_prob", "frames"])
        for g, v in sorted(videos.items()):
            w.writerow([g, v["label"], v["vote"], f"{v['vote_frac']:.3f}", f"{v['mean_prob']:.4f}", v["frames"]])
    _plot_roc(labels, probs, groups, out / "roc.png")

    f, v = result["frame"], result["video"]
    print(f"frame: n={f['n']} acc={_fmt(f['accuracy'])} auc={_fmt(f['auc'])}")
    print(f"video: n={v['n']} vote_acc={_fmt(v['majority_vote_accuracy'])} mean_prob_auc={_fmt(v['mean_prob_auc'])}")
    for s, r in result["per_source"].items():
        print(f"  {s:15s} frame_auc={_fmt(r['frame']['auc'])} "
              f"video_vote_acc={_fmt(r['video']['majority_vote_accuracy'])}")
    print(f"wrote {out}")


def _fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def _plot_roc(labels, probs, groups, path):
    if len(set(labels)) < 2:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    fpr, tpr, _ = roc_curve(labels, probs)
    ax.plot(fpr, tpr, label="frame")
    vid = defaultdict(list)
    lab = {}
    for g, y, p in zip(groups, labels, probs):
        vid[g].append(p)
        lab[g] = y
    fpr, tpr, _ = roc_curve([lab[g] for g in vid], [np.mean(vid[g]) for g in vid])
    ax.plot(fpr, tpr, label="video (mean prob)")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
