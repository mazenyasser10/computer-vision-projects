"""Imbalance-aware metrics: confusion matrix, precision/recall, specificity, AUCs,
threshold selection, and results stratified by a second variable (pneumonia subtype)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)


def binary_report(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a) / b if b else float("nan")
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)                      # sensitivity
    specificity = div(tn, tn + fp)
    f1 = div(2 * precision * recall, precision + recall) if tp else 0.0
    out = {
        "threshold": threshold,
        "n": int(len(y_true)),
        "prevalence": float(y_true.mean()) if len(y_true) else float("nan"),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "accuracy": div(tp + tn, len(y_true)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "npv": div(tn, tn + fn),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    return out


def pick_threshold(y_true, prob, mode: str = "youden", target_recall: float = 0.95) -> float:
    """Choose the decision threshold on the *validation* set.

    youden:  maximise sensitivity + specificity - 1.
    recall:  highest threshold that still reaches ``target_recall`` (screening
             setting: missing a sick patient costs more than a false alarm).
    f1:      maximise F1.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    if mode == "youden":
        fpr, tpr, thr = roc_curve(y_true, prob)
        return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))
    prec, rec, thr = precision_recall_curve(y_true, prob)
    prec, rec = prec[:-1], rec[:-1]
    if mode == "recall":
        ok = np.where(rec >= target_recall)[0]
        return float(thr[ok[-1]]) if len(ok) else float(thr[0])
    if mode == "f1":
        f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
        return float(thr[np.argmax(f1)])
    raise ValueError(mode)


def stratified_report(y_true, prob, groups, threshold: float) -> dict:
    """Per-subgroup detection rate. For the abnormal subgroups (bacterial, viral)
    this is recall within that subgroup; for 'normal' it is specificity."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    groups = np.asarray(groups)
    y_pred = (prob >= threshold).astype(int)
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        correct = (y_pred[m] == y_true[m]).mean()
        out[g] = {
            "n": int(m.sum()),
            "metric": "specificity" if g == "normal" else "recall",
            "value": float(correct),
            "mean_prob_pneumonia": float(prob[m].mean()),
        }
    return out
