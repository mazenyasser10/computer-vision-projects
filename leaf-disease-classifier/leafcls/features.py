"""Hand-crafted colour + texture features for the classical baseline.

Pipeline per image:
  1. resize to 256x256
  2. segment the leaf from the background (HSV saturation + Otsu, then
     morphological clean-up and keep the largest blob)
  3. colour features inside the leaf mask: HSV histogram + Lab mean/std
  4. texture features inside the mask: uniform LBP histograms at two radii
     and GLCM (Haralick) statistics on the grey image
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SIZE = 256


def leaf_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary uint8 mask (255 = leaf). Works well on plain backgrounds
    (PlantVillage); on cluttered field photos it is only a rough guess."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[..., 1], (5, 5), 0)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == biggest, 255, 0).astype(np.uint8)
    # If segmentation failed (tiny or nearly whole image is fine), fall back
    # to the full frame so we never return an empty mask.
    if m.mean() < 255 * 0.05:
        m[:] = 255
    return m


def _hist(values: np.ndarray, bins: int, rng: tuple[float, float]) -> np.ndarray:
    h, _ = np.histogram(values, bins=bins, range=rng)
    return h.astype(np.float32) / max(h.sum(), 1)


def color_features(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    sel = mask > 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[sel]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[sel].astype(np.float32)
    return np.concatenate([
        _hist(hsv[:, 0], 18, (0, 180)),   # hue: green vs yellow vs brown
        _hist(hsv[:, 1], 8, (0, 256)),
        _hist(hsv[:, 2], 8, (0, 256)),
        lab.mean(0) / 255.0,
        lab.std(0) / 255.0,
    ])


def texture_features(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sel = mask > 0
    feats = []
    for p, r in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(gray, p, r, method="uniform")
        feats.append(_hist(lbp[sel], p + 2, (0, p + 2)))
    # GLCM on the leaf's bounding box, quantised to 32 grey levels.
    ys, xs = np.where(sel)
    crop = (gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1] // 8).astype(np.uint8)
    glcm = graycomatrix(crop, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        v = graycoprops(glcm, prop)
        feats.append(np.array([v.mean(), v.std()], dtype=np.float32))
    return np.concatenate(feats)


def extract(bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    m = leaf_mask(img)
    return np.concatenate([color_features(img, m), texture_features(img, m)]).astype(np.float32)
