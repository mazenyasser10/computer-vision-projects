"""PyTorch dataset over a crop manifest."""
from __future__ import annotations

import io
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .manifest import Row, read_manifest

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class RandomJPEG:
    """Re-encode with a random JPEG quality: videos in the wild are re-compressed, and
    detectors that rely on pristine high-frequency traces collapse without this."""

    def __init__(self, q=(40, 95), p=0.5):
        self.q, self.p = q, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_transforms(size: int, train: bool):
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.5),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.2),
            RandomJPEG(),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class CropDataset(Dataset):
    def __init__(self, manifest: str | Path, split: str, size: int = 224, train: bool | None = None,
                 limit: int = 0):
        self.root = Path(manifest).parent
        self.rows: list[Row] = read_manifest(manifest, split)
        if limit and len(self.rows) > limit:
            self.rows = random.Random(0).sample(self.rows, limit)
        if not self.rows:
            raise ValueError(f"no rows for split {split!r} in {manifest}")
        self.tf = build_transforms(size, split == "train" if train is None else train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r.path).convert("RGB")
        return self.tf(img), torch.tensor(r.label, dtype=torch.float32), i

    @property
    def labels(self) -> list[int]:
        return [r.label for r in self.rows]

    def balanced_sampler(self) -> WeightedRandomSampler:
        """Sample real and fake crops equally often (FF++ has ~4 fakes per real)."""
        n_fake = sum(self.labels)
        n_real = len(self) - n_fake
        w = [0.5 / max(n_fake, 1) if y else 0.5 / max(n_real, 1) for y in self.labels]
        return WeightedRandomSampler(w, num_samples=len(self), replacement=True)
