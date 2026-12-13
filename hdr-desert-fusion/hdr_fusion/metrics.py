"""Simple, explainable quality numbers for the README tables."""
from __future__ import annotations

import cv2
import numpy as np

from .tonemap import luminance


def clipped_fraction(img8: np.ndarray) -> dict[str, float]:
    """Share of pixels crushed to black or blown to white (any channel)."""
    return {
        "black": float((img8.max(axis=2) <= 2).mean()),
        "white": float((img8.min(axis=2) >= 253).mean()),
    }


def region_detail(img8: np.ndarray, mask: np.ndarray) -> float:
    """Mean gradient magnitude inside `mask`: how much texture survives there."""
    gray = cv2.cvtColor(img8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    return float(mag[mask].mean()) if mask.any() else 0.0


def shadow_highlight_masks(radiance: np.ndarray, q: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    lum = luminance(radiance)
    lo, hi = np.quantile(lum, [q, 1 - q])
    return lum <= lo, lum >= hi


def log_radiance_rmse(est: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Scale-invariant RMSE of log luminance (Debevec's curve has a free scale)."""
    le = np.log(luminance(est) + 1e-6)
    lg = np.log(luminance(gt) + 1e-6)
    if valid is None:
        valid = np.ones(le.shape, bool)
    d = (le - lg)[valid]
    d = d - np.median(d)
    return float(np.sqrt(np.mean(d**2)))
