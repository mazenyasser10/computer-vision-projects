"""Dataset loading for the chest X-ray pneumonia screening task.

Expected folder layout (the layout of the public Kermany et al. chest X-ray
dataset, as distributed on Kaggle and Mendeley Data):

    <root>/
        train/NORMAL/*.jpeg
        train/PNEUMONIA/*.jpeg      # file names contain "bacteria" or "virus"
        val/...                     # the official val split has only 16 images
        test/NORMAL, test/PNEUMONIA

Because the official validation split is tiny, we build our own validation set
by holding out a stratified fraction of ``train``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["NORMAL", "PNEUMONIA"]  # index 1 is the "abnormal" / positive class
IMG_EXTS = {".jpeg", ".jpg", ".png", ".bmp"}

# ImageNet statistics, because the backbone was pretrained on ImageNet.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@dataclass
class Sample:
    path: Path
    label: int     # 0 = normal, 1 = pneumonia
    subtype: str   # "normal", "bacterial", "viral" or "unknown" (second variable for stratified reporting)


def subtype_from_name(path: Path, label: int) -> str:
    """The Kermany dataset encodes the pneumonia cause in the file name."""
    if label == 0:
        return "normal"
    name = path.name.lower()
    if "bacteria" in name:
        return "bacterial"
    if "virus" in name:
        return "viral"
    return "unknown"


def list_split(root: Path, split: str) -> list[Sample]:
    samples = []
    for label, cls in enumerate(CLASSES):
        folder = root / split / cls
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                samples.append(Sample(p, label, subtype_from_name(p, label)))
    return samples


def stratified_split(samples: list[Sample], val_frac: float, seed: int = 0):
    """Split per class so train and val keep the same class ratio."""
    rng = random.Random(seed)
    train, val = [], []
    for label in (0, 1):
        group = [s for s in samples if s.label == label]
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_frac))) if group else 0
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def build_transforms(img_size: int = 224, train: bool = False):
    if train:
        # Mild augmentation only: X-rays have a fixed orientation and anatomy,
        # so no horizontal flips (the heart is on the left).
        aug = [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(7),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:
        aug = [transforms.Resize(img_size), transforms.CenterCrop(img_size)]
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # backbone expects 3 channels
        *aug,
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L")


class XrayDataset(Dataset):
    def __init__(self, samples: list[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        x = self.transform(load_image(s.path))
        return x, torch.tensor(s.label, dtype=torch.long), i


def class_counts(samples: list[Sample]) -> list[int]:
    return [sum(s.label == c for s in samples) for c in (0, 1)]
