"""Sanity check of the severity score on the PlantVillage test split.

PlantVillage has no severity labels, so this checks what can be checked:
healthy leaves should score near 0 %, and leaves with spot or blight
diseases should score clearly higher. Writes

    results/severity_plantvillage_test.json   per-class statistics + AUCs
    results/severity_by_class.png             box plot per class
    results/severity_examples.jpg             photos with the measured lesions

    python scripts/severity_eval.py            # after scripts/make_splits.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leafcls.classes import CLASSES  # noqa: E402
from leafcls.data import load_split, read_bgr  # noqa: E402
from leafcls.report import UNDERCOUNTED  # noqa: E402
from leafcls.severity import grade_of, measure, overlay  # noqa: E402

RESULTS = ROOT / "results"


def main():
    spec = json.loads((ROOT / "data" / "splits.json").read_text())
    paths, labels = load_split(ROOT / "data" / "splits.json", ROOT / spec["data_root"])["test"]
    scores = {c: [] for c in CLASSES}
    examples = {c: [] for c in CLASSES}
    for p, y in zip(paths, labels):
        sev = measure(read_bgr(p))
        c = CLASSES[y]
        scores[c].append(sev.percent)
        if len(examples[c]) < 2:
            examples[c].append(sev)

    stats = {}
    for c, v in scores.items():
        v = np.array(v)
        grades = [grade_of(x) for x in v]
        stats[c] = {
            "n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "grade_share": {g: grades.count(g) / len(v) for g in ["none", "low", "moderate", "high"]},
        }

    def auc(diseased):
        y = [0] * len(scores["healthy"]) + [1] * sum(len(scores[c]) for c in diseased)
        s = scores["healthy"] + [x for c in diseased for x in scores[c]]
        return float(roc_auc_score(y, s))

    spot = [c for c in CLASSES if c != "healthy" and c not in UNDERCOUNTED]
    out = {
        "split": "PlantVillage test (40 images per class)",
        "per_class": stats,
        "auc_healthy_vs_all_diseases": auc([c for c in CLASSES if c != "healthy"]),
        "auc_healthy_vs_spot_and_blight": auc(spot),
        "spot_and_blight_classes": spot,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "severity_plantvillage_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_class"}, indent=2))
    for c, s in stats.items():
        print(f"{c:24s} median {s['median']:5.1f} %  p90 {s['p90']:5.1f} %")

    # Box plot, classes ordered by median.
    order = sorted(CLASSES, key=lambda c: np.median(scores[c]))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    mpl = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
    horiz = {"orientation": "horizontal"} if mpl >= (3, 10) else {"vert": False}
    ax.boxplot([scores[c] for c in order], showfliers=False, **horiz)
    ax.set_yticks(range(1, len(order) + 1), [c.replace("_", " ") for c in order])
    for x in (2, 10, 25):
        ax.axvline(x, color="#999", lw=0.8, ls="--")
    ax.set_xlabel("measured diseased leaf area (%)   dashed: grade limits 2 / 10 / 25 %")
    ax.set_title("Severity score on the PlantVillage test split (40 photos per class)")
    fig.tight_layout()
    fig.savefig(RESULTS / "severity_by_class.png", dpi=120)

    # Contact sheet: photo | overlay, two per class, five classes per row.
    tiles = []
    for c in CLASSES:
        for sev in examples[c]:
            a = cv2.resize(sev.image, (180, 180), interpolation=cv2.INTER_AREA)
            b = cv2.resize(overlay(sev), (180, 180), interpolation=cv2.INTER_AREA)
            t = np.hstack([a, b])
            cv2.putText(t, f"{c.replace('_', ' ')[:22]}  {sev.percent:.0f}%", (6, 172),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(RESULTS / "severity_examples.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
