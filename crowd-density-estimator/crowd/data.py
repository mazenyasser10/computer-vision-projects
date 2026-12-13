"""ShanghaiTech loading and ground-truth density maps.

A density map is an image whose pixels sum to the number of people.
Each annotated head becomes a small 2-D Gaussian with unit mass.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import scipy.io
from scipy.spatial import cKDTree

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data" / "ShanghaiTech"


def list_split(root: Path | str = DEFAULT_ROOT, part: str = "A", split: str = "train"):
    """Return [(image_path, gt_path), ...] for part 'A' or 'B', split 'train' or 'test'."""
    base = Path(root) / f"part_{part}" / f"{split}_data"
    imgs = sorted((base / "images").glob("*.jpg"), key=lambda p: int(p.stem.split("_")[-1]))
    if not imgs:
        raise FileNotFoundError(f"No images under {base}. Run scripts/download_shanghaitech.py first.")
    return [(p, base / "ground_truth" / f"GT_{p.stem}.mat") for p in imgs]


def load_points(gt_path: Path | str) -> np.ndarray:
    """Head positions as an (N, 2) float array of (x, y) pixels."""
    mat = scipy.io.loadmat(str(gt_path))
    pts = mat["image_info"][0, 0][0, 0][0]
    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(round(3 * sigma)))
    k = cv2.getGaussianKernel(2 * r + 1, sigma)
    return (k @ k.T).astype(np.float32)


def density_map(shape: tuple[int, int], points: np.ndarray, adaptive: bool = True,
                fixed_sigma: float = 4.0, beta: float = 0.3, k: int = 3,
                max_sigma: float = 25.0) -> np.ndarray:
    """Ground-truth density map of size `shape` (h, w).

    adaptive=True uses the geometry-adaptive kernel from the MCNN paper:
    sigma_i = beta * mean distance to the k nearest heads. That keeps far-away
    (small) heads sharp and near (large) heads wide. Each kernel is renormalised
    after clipping at the border, so the map always sums to len(points).
    """
    h, w = shape
    dens = np.zeros((h, w), np.float32)
    pts = points[(points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)]
    if len(pts) == 0:
        return dens
    if adaptive and len(pts) > k:
        dists, _ = cKDTree(pts).query(pts, k=k + 1)
        sigmas = np.clip(beta * dists[:, 1:].mean(axis=1), 1.0, max_sigma)
    else:
        sigmas = np.full(len(pts), fixed_sigma)
    cache: dict[float, np.ndarray] = {}
    for (x, y), s in zip(pts, sigmas):
        s = round(float(s), 1)
        if s not in cache:
            cache[s] = _gaussian_kernel(s)
        ker = cache[s]
        r = ker.shape[0] // 2
        cx, cy = int(x), int(y)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        patch = ker[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
        dens[y0:y1, x0:x1] += patch / patch.sum()
    return dens


def load_sample(img_path, gt_path, part: str = "A", cache_dir: Path | None = None):
    """Image (BGR uint8), points, density map. Density maps are cached as .npy."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    pts = load_points(gt_path)
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{part}_{Path(img_path).parent.parent.name}_{Path(img_path).stem}.npy"
        if cache.exists():
            return img, pts, np.load(cache)
    dens = density_map(img.shape[:2], pts, adaptive=(part == "A"))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, dens)
    return img, pts, dens


def block_sum(dens: np.ndarray, factor: int) -> np.ndarray:
    """Sum-pool a density map by `factor` (crops the remainder). Preserves the count."""
    h, w = (dens.shape[0] // factor) * factor, (dens.shape[1] // factor) * factor
    d = dens[:h, :w]
    return d.reshape(h // factor, factor, w // factor, factor).sum(axis=(1, 3))
