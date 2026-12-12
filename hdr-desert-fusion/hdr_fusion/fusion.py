"""Mertens et al. (2007) exposure fusion: a no-radiance-map baseline.

It blends the 8-bit exposures directly, weighting each pixel by contrast,
saturation and well-exposedness, using Laplacian pyramids to avoid seams.
"""
from __future__ import annotations

import cv2
import numpy as np


def _weights(img: np.ndarray, wc: float, ws: float, we: float, sigma: float = 0.2) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    contrast = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    saturation = f.std(axis=2)
    well = np.prod(np.exp(-((f - 0.5) ** 2) / (2 * sigma**2)), axis=2)
    return (contrast**wc) * (saturation**ws) * (well**we) + 1e-12


def _gauss_pyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img: np.ndarray, levels: int) -> list[np.ndarray]:
    g = _gauss_pyr(img, levels)
    lap = []
    for i in range(levels - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap.append(g[i] - up)
    lap.append(g[-1])
    return lap


def exposure_fusion(
    images: list[np.ndarray],
    wc: float = 1.0,
    ws: float = 1.0,
    we: float = 1.0,
    extra_weights: list[np.ndarray] | None = None,
) -> np.ndarray:
    h, w = images[0].shape[:2]
    levels = max(1, int(np.floor(np.log2(min(h, w)))) - 3)
    W = [_weights(im, wc, ws, we) for im in images]
    if extra_weights is not None:
        W = [a * b + 1e-12 for a, b in zip(W, extra_weights)]
    total = np.sum(W, axis=0)
    W = [x / total for x in W]
    fused = None
    for im, wt in zip(images, W):
        lp = _lap_pyr(im.astype(np.float32) / 255.0, levels)
        gp = _gauss_pyr(wt.astype(np.float32), levels)
        contrib = [l * g[..., None] for l, g in zip(lp, gp)]
        fused = contrib if fused is None else [a + b for a, b in zip(fused, contrib)]
    out = fused[-1]
    for lvl in reversed(fused[:-1]):
        out = cv2.pyrUp(out, dstsize=(lvl.shape[1], lvl.shape[0])) + lvl
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
