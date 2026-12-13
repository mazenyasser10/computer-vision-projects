"""Compare a run's per-frame bay states against ground truth (same CSV layout).

Ground-truth cells of -1 mean "unlabelled" and are skipped."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _read_states(path: str | Path) -> tuple[list[int], list[str], np.ndarray]:
    rows = list(csv.reader(Path(path).open()))
    header, body = rows[0], rows[1:]
    ids = header[2:]
    frames = [int(r[0]) for r in body]
    mat = np.array([[int(v) for v in r[2:]] for r in body], dtype=int)
    return frames, ids, mat


def evaluate(pred_csv: str | Path, gt_csv: str | Path) -> dict:
    pf, pids, pm = _read_states(pred_csv)
    gf, gids, gm = _read_states(gt_csv)
    gidx = {f: i for i, f in enumerate(gf)}
    rows = [i for i, f in enumerate(pf) if f in gidx]
    if not rows:
        raise ValueError("No overlapping frame numbers between prediction and ground truth.")
    col = [gids.index(b) for b in pids]
    p = pm[rows] > 0
    graw = gm[[gidx[pf[i]] for i in rows]][:, col]
    valid = graw >= 0
    g = graw > 0
    tp = int((p & g & valid).sum())
    tn = int((~p & ~g & valid).sum())
    fp = int((p & ~g & valid).sum())
    fn = int((~p & g & valid).sum())
    full = valid.all(1)  # count error only on frames where every bay is labelled
    count_err = np.abs(p[full].sum(1).astype(int) - g[full].sum(1).astype(int))
    if count_err.size == 0:
        count_err = np.array([np.nan])
    per_bay = {
        b: float((p[valid[:, k], k] == g[valid[:, k], k]).mean()) if valid[:, k].any() else float("nan")
        for k, b in enumerate(pids)
    }
    return {
        "frames": len(rows),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "count_mae": float(np.mean(count_err)),
        "count_exact": float(np.mean(count_err == 0)),
        "per_bay_accuracy": per_bay,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
