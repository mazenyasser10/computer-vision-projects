"""Diagnose leaf photos with both trained models.

    python predict.py samples/*.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import torch

from leafcls.classes import CLASSES
from leafcls.cnn import eval_tf, load_backbone, make_head, open_rgb
from leafcls.data import read_bgr
from leafcls.features import extract


HERE = Path(__file__).resolve().parent
CNN_PATH = HERE / "models" / "cnn_head.pt"
KNN_PATH = HERE / "models" / "classical_knn.joblib"


class Diagnoser:
    def __init__(self, cnn_path=CNN_PATH, knn_path=KNN_PATH):
        missing = [str(p) for p in (cnn_path, knn_path) if not Path(p).exists()]
        if missing:
            raise SystemExit(
                "Trained models not found: " + ", ".join(missing) + "\n"
                "Train them first (see README > How to run): "
                "python train_classical.py && python train_cnn.py")
        ck = torch.load(cnn_path, map_location="cpu")
        self.backbone = load_backbone()
        self.head = make_head(1280, len(ck["classes"]))
        self.head.load_state_dict(ck["head"])
        self.head.eval()
        self.knn = joblib.load(knn_path)

    @torch.no_grad()
    def cnn_probs(self, path) -> dict[str, float]:
        p = self.head(self.backbone(eval_tf(open_rgb(path))[None])).softmax(1)[0]
        return {c: float(v) for c, v in zip(CLASSES, p)}

    def knn_label(self, path) -> str:
        return CLASSES[int(self.knn.predict(extract(read_bgr(path))[None])[0])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    d = Diagnoser()
    for path in args.images:
        probs = sorted(d.cnn_probs(path).items(), key=lambda kv: -kv[1])[:3]
        top = ", ".join(f"{c} {p:.0%}" for c, p in probs)
        print(f"{path}\n  CNN: {top}\n  kNN: {d.knn_label(path)}")


if __name__ == "__main__":
    main()
