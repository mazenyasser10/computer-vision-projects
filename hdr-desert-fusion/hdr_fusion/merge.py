"""Weighted merge of a linearized bracket into a radiance map."""
from __future__ import annotations

import numpy as np

from .crf import hat_weight


def merge_radiance(
    images: list[np.ndarray],
    times: np.ndarray,
    response: np.ndarray,
    weights: list[np.ndarray] | None = None,
) -> np.ndarray:
    """ln E = sum_j w(Z_j) (g(Z_j) - ln t_j) / sum_j w(Z_j), per pixel and channel.

    `response` is the (256, 3) log-response table from `crf`. `weights`, if given,
    multiplies the per-pixel hat weight (used by ghost removal). Pixels that are
    clipped in every exposure fall back to the darkest (if bright) or brightest
    (if dark) frame, so the sun is not turned into a hole.
    """
    times = np.asarray(times, dtype=np.float64)
    log_t = np.log(times)
    num = np.zeros(images[0].shape, dtype=np.float64)
    den = np.zeros_like(num)
    for j, img in enumerate(images):
        w = hat_weight(img)
        if weights is not None:
            w = w * weights[j][..., None]
        g = response[img.reshape(-1, 3), np.arange(3)].reshape(img.shape)
        num += w * (g - log_t[j])
        den += w
    ln_e = np.zeros_like(num)
    ok = den > 1e-8
    ln_e[ok] = num[ok] / den[ok]
    if not ok.all():
        darkest, brightest = images[0], images[-1]
        g_dark = response[darkest.reshape(-1, 3), np.arange(3)].reshape(darkest.shape) - log_t[0]
        g_bright = response[brightest.reshape(-1, 3), np.arange(3)].reshape(brightest.shape) - log_t[-1]
        fallback = np.where(darkest >= 128, g_dark, g_bright)
        ln_e[~ok] = fallback[~ok]
    return np.exp(ln_e).astype(np.float32)
