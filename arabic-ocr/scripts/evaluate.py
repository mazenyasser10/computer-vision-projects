"""Character-level evaluation: accuracy, per-class accuracy, confusion matrix.

  python scripts/evaluate.py --model runs/combined.pt --data ahcd
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabic_ocr import data, model as M  # noqa: E402
from arabic_ocr.labels import LETTERS, NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", default=["ahcd"], choices=["ahcd", "hijja"])
    ap.add_argument("--out", default="outputs/eval")
    a = ap.parse_args()

    net, _ = M.load(a.model)
    _, _, xte, yte = data.load(a.data)
    k = int(yte.max()) + 1
    preds = []
    with torch.no_grad():
        for x, _ in DataLoader(data.CharDataset(xte, yte), 512):
            logits = net(x)[:, :k]  # AHCD has no hamza class: restrict to its 28 classes
            preds.append(logits.argmax(1))
    p = torch.cat(preds).numpy()
    acc = float((p == yte).mean())
    cm = np.zeros((k, k), int)
    np.add.at(cm, (yte, p), 1)
    per_class = cm.diagonal() / cm.sum(1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:8], off.shape))[0]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(a.model).stem}_on_{'+'.join(a.data)}"
    print(f"{name}: accuracy {acc:.4f} on {len(yte)} test images")
    print("hardest classes:", ", ".join(f"{NAMES[i]} {per_class[i]:.3f}" for i in np.argsort(per_class)[:5]))
    print("top confusions (true -> predicted):",
          ", ".join(f"{NAMES[t]}->{NAMES[q]} x{off[t, q]}" for t, q in top))
    (out / f"{name}.json").write_text(json.dumps({
        "model": a.model, "data": a.data, "accuracy": acc,
        "per_class": {NAMES[i]: float(per_class[i]) for i in range(k)},
        "top_confusions": [[NAMES[t], NAMES[q], int(off[t, q])] for t, q in top],
    }, indent=1))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 8))
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(k), NAMES[:k], rotation=90, fontsize=7)
        ax.set_yticks(range(k), NAMES[:k], fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{name}  acc={acc:.3f}")
        fig.tight_layout()
        fig.savefig(out / f"{name}_confusion.png", dpi=120)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
