"""Loading AHCD and Hijja into a common format.

Common format: uint8 arrays of shape (N, 32, 32), white strokes on black,
upright, plus 0-based int64 labels (see labels.py).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _read_csv(path, skip_header):
    return np.loadtxt(path, delimiter=",", skiprows=1 if skip_header else 0)


def _cache(name, loader):
    """Parse the CSVs once and keep a compressed .npz next to them."""
    cache = DATA_DIR / f"{name}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["xtr"], z["ytr"], z["xte"], z["yte"]
    out = loader()
    np.savez_compressed(cache, xtr=out[0], ytr=out[1], xte=out[2], yte=out[3])
    return out


def load_ahcd():
    d = DATA_DIR / "ahcd"

    def loader():
        def imgs(f):
            x = _read_csv(d / f, False).astype(np.uint8).reshape(-1, 32, 32)
            return np.ascontiguousarray(x.transpose(0, 2, 1))  # AHCD is stored transposed

        def labels(f):
            return _read_csv(d / f, False).astype(np.int64).reshape(-1) - 1

        return (imgs("csvTrainImages 13440x1024.csv"), labels("csvTrainLabel 13440x1.csv"),
                imgs("csvTestImages 3360x1024.csv"), labels("csvTestLabel 3360x1.csv"))

    return _cache("ahcd", loader)


def load_hijja():
    d = DATA_DIR / "hijja"

    def loader():
        def imgs(f):
            return _read_csv(d / f, True).astype(np.uint8).reshape(-1, 32, 32)

        def labels(f):
            return _read_csv(d / f, True).astype(np.int64).reshape(-1) - 1

        return (imgs("X_train.csv"), labels("y_train.csv"),
                imgs("X_test.csv"), labels("y_test.csv"))

    return _cache("hijja", loader)


LOADERS = {"ahcd": load_ahcd, "hijja": load_hijja}


def normalize(images):
    """Re-crop every image to its ink bounding box and re-pad it exactly like
    ``preprocess.to_model_input`` does for segmented characters, so training images
    and characters cut out of real photos share one geometry (AHCD letters fill the
    frame, Hijja letters are often small and off-centre)."""
    from .preprocess import Box, to_model_input

    out = np.empty_like(images)
    for i, im in enumerate(images):
        ys, xs = np.nonzero(im > 32)
        if len(xs) == 0:
            out[i] = im
            continue
        box = Box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, len(xs))
        out[i] = to_model_input(im, box, target_ink=0)
    return out


def load(names, normalized=True):
    """Load and concatenate one or more datasets ("ahcd", "hijja")."""
    parts = [LOADERS[n]() for n in names]
    xtr, ytr, xte, yte = (np.concatenate([p[i] for p in parts]) for i in range(4))
    if normalized:
        xtr, xte = normalize(xtr), normalize(xte)
    return xtr, ytr, xte, yte


class CharDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.x = torch.from_numpy(images).float().div_(255).unsqueeze(1)
        self.y = torch.from_numpy(labels)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.augment:
            x = random_affine(x)
            x = random_stroke(x)
        return x, self.y[i]


def random_stroke(x, p=0.5):
    """Randomly thicken or thin the strokes (3x3 grey dilation / erosion), so the
    classifier does not depend on pen width, which varies a lot between the datasets
    and real photos after binarization."""
    import torch.nn.functional as F

    r = torch.rand(1).item()
    if r < p / 2:
        return F.max_pool2d(x[None], 3, 1, 1)[0]
    if r < p:
        thin = -F.max_pool2d(-x[None], 3, 1, 1)[0]
        return thin if thin.max() > 0.3 else x  # don't erase thin letters entirely
    return x


def random_affine(x, max_rot=12, max_shift=0.1, scale=(0.85, 1.15)):
    """Small rotation / shift / scale. No flips: mirrored letters are different letters."""
    import torch.nn.functional as F

    ang = torch.empty(1).uniform_(-max_rot, max_rot).item() * np.pi / 180
    s = torch.empty(1).uniform_(*scale).item()
    tx, ty = torch.empty(2).uniform_(-max_shift, max_shift).tolist()
    cos, sin = np.cos(ang) / s, np.sin(ang) / s
    theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32)
    grid = F.affine_grid(theta[None], (1, *x.shape), align_corners=False)
    return F.grid_sample(x[None], grid, align_corners=False, padding_mode="zeros")[0]
