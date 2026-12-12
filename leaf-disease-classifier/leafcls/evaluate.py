"""Metrics and plots shared by both models."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

from .classes import CLASSES  # noqa: E402


def report(name: str, y_true, y_pred, out_dir: str | Path = "results",
           labels: list[int] | None = None) -> dict:
    """Print + save accuracy, macro-F1 and a confusion-matrix figure.

    `labels` restricts the rows/F1 to the classes present in the test set
    (PlantDoc only has 8 of the 10 classes); predictions of the missing
    classes still count as errors.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = labels if labels is not None else sorted(set(np.asarray(y_true).tolist()))
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    res = {"name": name, "n": int(len(y_true)), "accuracy": round(float(acc), 4),
           "macro_f1": round(float(f1), 4)}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm = cm[labels]  # rows: true classes present; columns: all 10 predictions
    fig, ax = plt.subplots(figsize=(8, 6))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.6 else "black", fontsize=8)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), [CLASSES[i] for i in labels], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{name}: acc {acc:.1%}, macro-F1 {f1:.3f}")
    fig.tight_layout()
    fig.savefig(out / f"{name}_confusion.png", dpi=110)
    plt.close(fig)
    print(f"{name:32s} n={len(y_true):4d}  acc={acc:.4f}  macroF1={f1:.4f}")
    return res
