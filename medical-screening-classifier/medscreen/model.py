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


# ImageNet weights for the same ResNet-18 architecture, trained by timm
# ("ResNet strikes back" A1 recipe, Apache-2.0) and hosted on GitHub releases.
# Used when download.pytorch.org is unreachable; the state-dict keys match
# torchvision's resnet18 exactly.
TIMM_GITHUB_WEIGHTS = {
    "resnet18": "https://github.com/huggingface/pytorch-image-models/releases/download/"
                "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth",
}


def build_model(backbone: str = "resnet18", pretrained: bool | str = True,
                unfreeze_last: bool = False, dropout: float = 0.3) -> nn.Module:
    """pretrained: True / "torchvision" for torchvision's ImageNet weights,
    "timm-github" for the timm weights above, a file path, or False."""
    ctor, weights = BACKBONES[backbone]
    if pretrained is True or pretrained == "torchvision":
        net = ctor(weights=weights)
    else:
        net = ctor(weights=None)
        if pretrained == "timm-github":
            if backbone not in TIMM_GITHUB_WEIGHTS:
                raise ValueError(f"no GitHub-hosted weights for {backbone}")
            sd = torch.hub.load_state_dict_from_url(TIMM_GITHUB_WEIGHTS[backbone], map_location="cpu")
            net.load_state_dict(sd)
        elif pretrained:
            net.load_state_dict(torch.load(pretrained, map_location="cpu"))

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
