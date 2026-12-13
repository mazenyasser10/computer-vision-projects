"""Transfer-learned real/fake classifier: an ImageNet backbone with a 1-logit head."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

BACKBONES = {
    # name: (constructor, weights enum, name of the classifier attribute)
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b4": (models.efficientnet_b4, models.EfficientNet_B4_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}


def build_model(name: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONES)}")
    ctor, weights = BACKBONES[name]
    m = ctor(weights=weights if pretrained else None)
    if name.startswith("efficientnet"):
        in_f = m.classifier[-1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
    elif name.startswith("resnet"):
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    elif name.startswith("convnext"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
    return m


def head_parameters(model: nn.Module, name: str):
    return (model.fc if name.startswith("resnet") else model.classifier).parameters()


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional block, used as the Grad-CAM target."""
    if name.startswith("efficientnet") or name.startswith("convnext"):
        return model.features[-1]
    return model.layer4


def save_checkpoint(path, model, name, size, extra=None):
    torch.save({"backbone": name, "size": size, "state_dict": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["backbone"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck
