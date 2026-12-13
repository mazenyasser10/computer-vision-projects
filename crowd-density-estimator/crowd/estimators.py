"""One interface over both counters: `est.density(img_bgr) -> HxW density map`."""
from __future__ import annotations

import pickle
from pathlib import Path


class _Classical:
    name = "classical"

    def __init__(self, path):
        with open(path, "rb") as f:
            self.model = pickle.load(f)

    def density(self, img_bgr):
        return self.model.predict_density(img_bgr)


class _CNN:
    name = "cnn"

    def __init__(self, path):
        import torch

        from .model import build_model

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_model(ckpt["model"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def density(self, img_bgr):
        from .model import predict_density

        return predict_density(self.model, img_bgr)


def load_estimator(path):
    path = Path(path)
    if path.suffix == ".pkl":
        return _Classical(path)
    if path.suffix in {".pt", ".pth"}:
        return _CNN(path)
    raise ValueError(f"don't know how to load {path}")
