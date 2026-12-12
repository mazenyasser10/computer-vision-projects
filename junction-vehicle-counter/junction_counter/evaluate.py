"""Scoring a run against ground-truth crossings (synthetic junction or hand-labelled video)."""
from __future__ import annotations

from collections import Counter, defaultdict


def match_events(pred: list[dict], gt: list[dict], tol_frames: int = 15):
    """Greedy one-to-one matching of predicted and true crossings on the same line and
    direction within ``tol_frames``. Returns (pairs, unmatched_pred, unmatched_gt)."""
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p["line"] == g["line"] and p["direction"] == g["direction"]:
                dt = abs(p["frame"] - g["frame"])
                if dt <= tol_frames:
                    cands.append((dt, i, j))
    cands.sort()
    up, ug, pairs = set(), set(), []
    for _, i, j in cands:
        if i in up or j in ug:
            continue
        up.add(i)
        ug.add(j)
        pairs.append((pred[i], gt[j]))
    return (pairs, [p for i, p in enumerate(pred) if i not in up],
            [g for j, g in enumerate(gt) if j not in ug])


def score(pred: list[dict], gt: list[dict], classes: list[str], tol_frames: int = 15) -> dict:
    pairs, fp, fn = match_events(pred, gt, tol_frames)
    n_p, n_g = len(pred), len(gt)
    prec = len(pairs) / n_p if n_p else 0.0
    rec = len(pairs) / n_g if n_g else 0.0
    cm = {t: {p: 0 for p in classes} for t in classes}
    for p, g in pairs:
        if g["label"] in cm and p["label"] in cm[g["label"]]:
            cm[g["label"]][p["label"]] += 1
    correct = sum(cm[c][c] for c in classes)
    # Count error per (line, direction, class) cell, the numbers a traffic engineer reads.
    pc = Counter((e["line"], e["direction"], e["label"]) for e in pred)
    gc = Counter((e["line"], e["direction"], e["label"]) for e in gt)
    cells = set(pc) | set(gc)
    by_class_pred: dict = defaultdict(int)
    by_class_gt: dict = defaultdict(int)
    for (_, _, c), n in pc.items():
        by_class_pred[c] += n
    for (_, _, c), n in gc.items():
        by_class_gt[c] += n
    return {
        "gt_crossings": n_g, "pred_crossings": n_p,
        "detection_precision": round(prec, 3), "detection_recall": round(rec, 3),
        "detection_f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        "total_count_error_pct": round(100 * (n_p - n_g) / n_g, 1) if n_g else None,
        "class_accuracy_on_matched": round(correct / len(pairs), 3) if pairs else None,
        "cell_abs_error": sum(abs(pc[k] - gc[k]) for k in cells),
        "by_class_pred": dict(sorted(by_class_pred.items())),
        "by_class_gt": dict(sorted(by_class_gt.items())),
        "confusion": cm,
        "missed": len(fn), "spurious": len(fp),
    }
