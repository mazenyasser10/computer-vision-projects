"""Frame-level and video-level metrics."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def _safe_auc(y, p):
    """AUC, or None when only one class is present (keeps metrics.json valid JSON)."""
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def frame_metrics(labels, probs, thr: float = 0.5) -> dict:
    y, p = np.asarray(labels), np.asarray(probs)
    pred = (p >= thr).astype(int)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "auc": _safe_auc(y, p),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def aggregate_videos(groups, labels, probs, thr: float = 0.5) -> dict[str, dict]:
    """Per video: majority vote of frame decisions, and mean probability."""
    by = defaultdict(list)
    lab = {}
    for g, y, p in zip(groups, labels, probs):
        by[g].append(p)
        lab[g] = y
    out = {}
    for g, ps in by.items():
        ps = np.asarray(ps)
        votes = (ps >= thr).mean()
        # majority vote; exact ties fall back to the mean probability
        vote = int(votes > 0.5) if votes != 0.5 else int(ps.mean() >= thr)
        out[g] = {"label": lab[g], "vote": vote, "vote_frac": float(votes),
                  "mean_prob": float(ps.mean()), "frames": int(len(ps))}
    return out


def video_metrics(videos: dict[str, dict], thr: float = 0.5) -> dict:
    y = [v["label"] for v in videos.values()]
    vote = [v["vote"] for v in videos.values()]
    mean = [v["mean_prob"] for v in videos.values()]
    return {
        "n": len(y),
        "majority_vote_accuracy": float(accuracy_score(y, vote)) if y else None,
        "majority_vote_confusion": confusion_matrix(y, vote, labels=[0, 1]).tolist() if y else [],
        "mean_prob_accuracy": float(accuracy_score(y, [int(m >= thr) for m in mean])) if y else None,
        "vote_frac_auc": _safe_auc(y, [v["vote_frac"] for v in videos.values()]),
        "mean_prob_auc": _safe_auc(y, mean),
    }
