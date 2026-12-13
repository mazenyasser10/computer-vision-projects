"""Turn a rectified photo into a clean 'scanned' page."""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("bw", "gray", "color", "none")


def _background(gray: np.ndarray) -> np.ndarray:
    """Estimate the paper's illumination: dilate away dark ink, then blur heavily."""
    k = max(15, (min(gray.shape[:2]) // 30) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.medianBlur(bg, 21)


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by the estimated background to remove shadows and lighting gradients."""
    bg = _background(gray).astype(np.float32)
    out = gray.astype(np.float32) / np.maximum(bg, 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance_color(image: np.ndarray) -> np.ndarray:
    """Colour-preserving clean-up for ID cards and pages with figures.

    Shadow removal by background division (used for bw/gray) assumes the page
    is mostly white; on a card with a large dark header or photo it would
    blow those regions out. Instead: white-balance on the brightest pixels
    (assumed to be paper / card stock), then CLAHE on the Lab lightness only,
    which evens out local contrast without shifting hues.
    """
    if image.ndim == 2:
        return cv2.createCLAHE(2.0, (8, 8)).apply(image)
    img = image.astype(np.float32)
    lum = img.mean(axis=2)
    bright = lum >= np.percentile(lum, 90)
    white = img[bright].mean(axis=0)
    img = np.clip(img * (white.mean() / np.maximum(white, 1)), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(image: np.ndarray, mode: str = "bw", block_frac: float = 1 / 25, C: int = 12) -> np.ndarray:
    """Post-process a rectified scan.

    bw    : illumination flattening + adaptive Gaussian threshold (brief's 'scanned' look)
    gray  : illumination flattening + contrast stretch
    color : white balance + CLAHE on lightness, keeps colours (good for ID cards, photos)
    none  : return as-is
    """
    if mode == "none":
        return image
    if mode == "color":
        return enhance_color(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    flat = flatten_illumination(gray)
    if mode == "gray":
        return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)
    if mode == "bw":
        block = max(11, int(min(flat.shape) * block_frac) | 1)
        bw = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, C)
        return cv2.medianBlur(bw, 3)  # remove salt-and-pepper specks
    raise ValueError(f"mode must be one of {MODES}")
