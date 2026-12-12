"""Tone mapping: compress the radiance map back to a displayable 8-bit image."""
from __future__ import annotations

import cv2
import numpy as np


def luminance(rgb_lin: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of a linear BGR image."""
    b, g, r = rgb_lin[..., 0], rgb_lin[..., 1], rgb_lin[..., 2]
    return 0.0722 * b + 0.7152 * g + 0.2126 * r


def linear_to_srgb8(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(c * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _apply_luminance(hdr: np.ndarray, lum: np.ndarray, new_lum: np.ndarray, saturation: float) -> np.ndarray:
    ratio = hdr / np.maximum(lum[..., None], 1e-9)
    return np.power(ratio, saturation) * new_lum[..., None]


def reinhard_global(hdr: np.ndarray, key: float = 0.18, white: float | None = None, saturation: float = 0.8) -> np.ndarray:
    """Reinhard et al. (2002) global operator with burn-out white point."""
    lum = luminance(hdr)
    log_avg = np.exp(np.mean(np.log(lum + 1e-6)))
    L = key / log_avg * lum
    Lw = np.percentile(L, 99.9) if white is None else white
    Ld = L * (1 + L / (Lw * Lw)) / (1 + L)
    return linear_to_srgb8(_apply_luminance(hdr, lum, Ld, saturation))


def reinhard_local(
    hdr: np.ndarray,
    key: float = 0.18,
    saturation: float = 0.8,
    sigma_space: float = 16.0,
    detail_boost: float = 1.2,
    compression: float = 0.35,
) -> np.ndarray:
    """Base/detail tone mapping (Durand & Dorsey 2002 style) with a bilateral base layer.

    The base layer carries the huge sun/shadow range and is compressed hard; the
    detail layer (texture in sand, stone, faces in shade) is kept or boosted.
    """
    lum = luminance(hdr)
    log_l = np.log10(lum + 1e-6).astype(np.float32)
    rng = float(np.ptp(log_l)) or 1.0
    base = cv2.bilateralFilter(log_l, d=-1, sigmaColor=0.1 * rng + 0.05, sigmaSpace=sigma_space)
    detail = log_l - base
    base_c = (base - base.max()) * compression
    out_log = base_c + detail_boost * detail
    L = np.power(10.0, out_log)
    # Re-key so the scene average lands on mid-grey, then soft-clip.
    L = L * key / np.exp(np.mean(np.log(L + 1e-6)))
    Ld = L / (1 + L) * 1.6
    return linear_to_srgb8(_apply_luminance(hdr, lum, Ld, saturation))


def drago(hdr: np.ndarray, gamma: float = 2.2, saturation: float = 0.9, bias: float = 0.85) -> np.ndarray:
    """OpenCV's Drago operator, as a reference comparison."""
    tm = cv2.createTonemapDrago(gamma=gamma, saturation=saturation, bias=bias)
    out = tm.process(hdr.astype(np.float32))
    return np.clip(np.nan_to_num(out) * 255, 0, 255).astype(np.uint8)


OPERATORS = {
    "reinhard": reinhard_global,
    "local": reinhard_local,
    "drago": drago,
}
