"""Loading images from the on-disk layout  <root>/<class_name>/<image>."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .classes import CLASSES

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root: str | Path, classes: list[str] = CLASSES):
    """Return (paths, labels) for every image under root/<class>/."""
    root = Path(root)
    paths, labels = [], []
    for idx, name in enumerate(classes):
        folder = root / name
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                paths.append(p)
                labels.append(idx)
    return paths, np.array(labels, dtype=np.int64)


def read_bgr(path: str | Path, size: int | None = None) -> np.ndarray:
    """Read an image as BGR uint8, optionally resized so it is size x size."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read image {path}")
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def load_split(split_file: str | Path, data_root: str | Path):
    """Read splits.json written by scripts/make_splits.py."""
    spec = json.loads(Path(split_file).read_text())
    out = {}
    for split, items in spec["splits"].items():
        paths = [Path(data_root) / rel for rel, _ in items]
        labels = np.array([CLASSES.index(c) for _, c in items], dtype=np.int64)
        out[split] = (paths, labels)
    return out
