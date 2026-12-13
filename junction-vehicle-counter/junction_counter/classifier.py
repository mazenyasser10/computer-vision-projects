"""Vehicle-type classifiers for tracked crops.

* ``CNNClassifier``: an ImageNet-pretrained MobileNetV3 fine-tuned on vehicle crops (transfer
  learning, see ``train.py``). One track has several crops; their softmax outputs are averaged.
* ``SizeClassifier``: the no-learning baseline: thresholds on blob area and aspect ratio. Used
  when no CNN checkpoint is given, and as the comparison point in the README.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["bus", "car", "motorcycle", "truck"]  # alphabetical = ImageFolder order
DEFAULT_ARCH = "mobilenetv3_large_100"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int, arch: str = DEFAULT_ARCH, pretrained: bool = True,
                weights_file: str | None = None):
    """timm model with a fresh classification head.

    ``weights_file`` points at a local ImageNet checkpoint (see scripts/download_backbone.py);
    without it timm fetches the pretrained weights from the Hugging Face hub.
    """
    import timm

    kw = {}
    if pretrained and weights_file:
        kw["pretrained_cfg_overlay"] = dict(file=str(weights_file))
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, **kw)


def preprocess(crops_bgr: list[np.ndarray], size: int = 160) -> np.ndarray:
    """BGR crops -> normalised NCHW float32 batch. Letterboxes to keep the aspect ratio,
    because a bus squashed into a square looks like a car."""
    out = np.zeros((len(crops_bgr), 3, size, size), np.float32)
    mean = np.array(IMAGENET_MEAN, np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, np.float32)[:, None, None]
    for i, c in enumerate(crops_bgr):
        sq = letterbox(c, size)
        rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        out[i] = (rgb.transpose(2, 0, 1) - mean) / std
    return out


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = r
    return canvas


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: dict[str, float]


class CNNClassifier:
    def __init__(self, checkpoint: str | Path, device: str | None = None) -> None:
        import torch

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.classes: list[str] = ck["classes"]
        self.img_size: int = ck.get("img_size", 160)
        self.model = build_model(len(self.classes), ck.get("arch", DEFAULT_ARCH), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self._torch = torch

    def predict(self, crops_bgr: list[np.ndarray], **_) -> Prediction:
        torch = self._torch
        x = torch.from_numpy(preprocess(crops_bgr, self.img_size)).to(self.device)
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1).mean(0).cpu().numpy()
        i = int(p.argmax())
        return Prediction(self.classes[i], float(p[i]), dict(zip(self.classes, map(float, p))))


@dataclass
class SizeClassifier:
    """Baseline from blob geometry only. Thresholds are in px^2 for the camera at hand and must
    be tuned per scene (see configs/*.json, key "size_classifier")."""
    motorcycle_max_area: float = 1500
    car_max_area: float = 9000
    truck_max_area: float = 20000
    bus_min_elongation: float = 2.2  # long side / short side

    def predict(self, crops_bgr: list[np.ndarray], areas: list[float] | None = None) -> Prediction:
        a = float(np.median(areas)) if areas else 0.0
        h, w = crops_bgr[0].shape[:2] if crops_bgr else (1, 1)
        elong = max(h, w) / max(min(h, w), 1)
        if a <= self.motorcycle_max_area:
            lab = "motorcycle"
        elif a <= self.car_max_area:
            lab = "car"
        elif a <= self.truck_max_area and elong < self.bus_min_elongation:
            lab = "truck"
        else:
            lab = "bus"
        return Prediction(lab, 1.0, {lab: 1.0})
