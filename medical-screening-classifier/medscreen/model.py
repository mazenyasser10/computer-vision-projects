"""Transfer-learned CNN: frozen pretrained backbone + a new classification head."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
}


def build_model(backbone: str = "resnet18", pretrained: bool = True,
                unfreeze_last: bool = False, dropout: float = 0.3) -> nn.Module:
    ctor, weights = BACKBONES[backbone]
    net = ctor(weights=weights if pretrained else None)

    # 1) Freeze the whole pretrained feature extractor.
    for p in net.parameters():
        p.requires_grad = False

    # 2) Replace the ImageNet head with a fresh 2-class head (trainable).
    if backbone.startswith("resnet"):
        in_f = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        last_block = net.layer4
    else:  # densenet
        in_f = net.classifier.in_features
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 2))
        last_block = net.features.denseblock4

    # 3) Optional fine-tuning stage: also train the last conv block.
    if unfreeze_last:
        for p in last_block.parameters():
            p.requires_grad = True
    return net


def trainable_parameters(net: nn.Module):
    return [p for p in net.parameters() if p.requires_grad]


def save_checkpoint(path, net, backbone, img_size, threshold, extra=None):
    torch.save({
        "state_dict": net.state_dict(),
        "backbone": backbone,
        "img_size": img_size,
        "threshold": threshold,
        **(extra or {}),
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = build_model(ckpt["backbone"], pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net, ckpt
