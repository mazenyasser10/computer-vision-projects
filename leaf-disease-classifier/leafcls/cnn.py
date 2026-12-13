"""Transfer-learned CNN: a frozen ImageNet-pretrained MobileNetV3-Large
backbone (timm) plus a new linear head for our 10 classes."""
from __future__ import annotations

import timm
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

BACKBONE = "mobilenetv3_large_100"
# ImageNet weights for this timm model, served from a GitHub release so they
# download even where the Hugging Face hub is not reachable.
WEIGHTS_URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
               "v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG = 224

eval_tf = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])
train_tf = T.Compose([
    T.RandomResizedCrop(IMG, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(0.3, 0.3, 0.2, 0.03),
    T.ToTensor(), T.Normalize(MEAN, STD),
])


def load_backbone() -> nn.Module:
    """Pretrained backbone with the ImageNet classifier removed (1280-d out)."""
    model = timm.create_model(BACKBONE, pretrained=False)
    sd = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu", progress=False)
    model.load_state_dict(sd)
    model.reset_classifier(0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_head(in_dim: int, n_classes: int, dropout: float = 0.2) -> nn.Module:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, n_classes))


def open_rgb(path) -> Image.Image:
    return Image.open(path).convert("RGB")
