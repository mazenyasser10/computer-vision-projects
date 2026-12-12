"""Lightweight CNN density regressors.

Both models output a density map at 1/8 of the input resolution. Its sum is the
predicted count. Ground truth is sum-pooled by 8 to match, which keeps the count.

- LightDensityNet: ~0.4M parameters, trains from scratch on a CPU. A VGG-style
  front end (stride 8) followed by dilated convolutions for context, in the spirit
  of CSRNet but much narrower.
- MobileDensityNet: ImageNet-pretrained MobileNetV2 front end (needs the weights
  download from download.pytorch.org on first use) with the same dilated back end.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUT_STRIDE = 8
DENSITY_SCALE = 100.0  # targets are multiplied by this for better-conditioned training


def _conv(cin, cout, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class DilatedBackEnd(nn.Module):
    def __init__(self, cin: int):
        super().__init__()
        self.body = nn.Sequential(_conv(cin, 128, 2), _conv(128, 64, 2), _conv(64, 32, 2))
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        return F.relu(self.head(self.body(x)))


class LightDensityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(
            _conv(3, 24), _conv(24, 24), nn.MaxPool2d(2),
            _conv(24, 48), _conv(48, 48), nn.MaxPool2d(2),
            _conv(48, 96), _conv(96, 96), _conv(96, 96), nn.MaxPool2d(2),
            _conv(96, 128), _conv(128, 128),
        )
        self.back = DilatedBackEnd(128)

    def forward(self, x):
        return self.back(self.front(x))


class MobileDensityNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        # features[:7] ends at stride 8 with 32 channels; [:14] at stride 16 with 96.
        self.front = mobilenet_v2(weights=weights).features[:14]
        self.back = DilatedBackEnd(96)

    def forward(self, x):
        y = self.back(self.front(x))
        return F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False) / 4.0


def build_model(name: str = "light", pretrained: bool = True) -> nn.Module:
    if name == "light":
        return LightDensityNet()
    if name == "mobilenet":
        return MobileDensityNet(pretrained=pretrained)
    raise ValueError(f"unknown model {name!r}")


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(img_bgr) -> torch.Tensor:
    """BGR uint8 HxWx3 -> normalised 1x3xHxW float tensor."""
    x = torch.from_numpy(img_bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return (x - MEAN) / STD


@torch.no_grad()
def predict_density(model: nn.Module, img_bgr, max_side: int = 1536):
    """Full-resolution density map (numpy, sums to the predicted count)."""
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    work = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    wh, ww = work.shape[:2]
    ph, pw = (-wh) % OUTPUT_STRIDE, (-ww) % OUTPUT_STRIDE
    work = cv2.copyMakeBorder(work, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    model.eval()
    out = model(to_tensor(work))[0, 0].numpy() / DENSITY_SCALE
    out = out[: wh // OUTPUT_STRIDE + (1 if wh % OUTPUT_STRIDE else 0), : ww // OUTPUT_STRIDE + (1 if ww % OUTPUT_STRIDE else 0)]
    count = float(out.sum())
    full = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    full = np.clip(full, 0, None)
    return full * (count / max(full.sum(), 1e-8))
