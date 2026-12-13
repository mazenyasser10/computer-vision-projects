"""Linearization: undo the camera response so pixel values are proportional to light.

Two options:
* `gamma`: assume the standard sRGB curve (good default for phone JPEGs).
* `debevec`: recover the response curve from the bracket itself by solving the
  Debevec & Malik (1997) least-squares system per channel.
"""
from __future__ import annotations

import numpy as np


def hat_weight(z: np.ndarray | int, zmin: int = 0, zmax: int = 255) -> np.ndarray:
    """Triangle weight: trust mid-tones, distrust values near black or clipping."""
    z = np.asarray(z, dtype=np.float64)
    mid = 0.5 * (zmin + zmax)
    return np.where(z <= mid, z - zmin, zmax - z)


def srgb_to_linear(img8: np.ndarray) -> np.ndarray:
    """Inverse sRGB transfer function, 8-bit in, float [0, 1] out."""
    c = img8.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gamma_response() -> np.ndarray:
    """Log-response table g(z) = ln(linear(z)) for the sRGB curve, shape (256, 3)."""
    z = np.arange(256)
    lin = srgb_to_linear(z)
    g = np.log(np.maximum(lin, 1e-6))
    return np.repeat(g[:, None], 3, axis=1)


def _sample_pixels(images: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Pick pixel locations that cover the whole 0-255 range in every exposure.

    Sampling by the middle exposure alone leaves the top of the curve (200-255)
    almost unconstrained in a desert scene, because the bright half of that
    frame is clipped. So we stratify by brightness in each exposure in turn.
    """
    h, w = images[0].shape[:2]
    bins = np.linspace(0, 256, 17)
    per_cell = max(1, n // (16 * len(images)))
    picks = []
    for im in images:
        v = im.mean(axis=2).ravel()
        for lo, hi in zip(bins[:-1], bins[1:]):
            idx = np.flatnonzero((v >= lo) & (v < hi))
            if idx.size:
                picks.append(rng.choice(idx, size=min(per_cell, idx.size), replace=False))
    if not picks:
        return rng.choice(h * w, size=n, replace=False)
    return np.unique(np.concatenate(picks))


def _solve_channel(Z: np.ndarray, log_t: np.ndarray, w: np.ndarray, smoothness: float) -> tuple[np.ndarray, np.ndarray]:
    """Debevec & Malik least squares for one channel. Z is (n_px, n_img) uint8."""
    n_px, n_img = Z.shape
    n_eq = n_px * n_img + 1 + 254
    A = np.zeros((n_eq, 256 + n_px))
    b = np.zeros(n_eq)
    rows = np.arange(n_px * n_img)
    z = Z.ravel()
    px = np.repeat(np.arange(n_px), n_img)
    wij = w[z]
    A[rows, z] = wij
    A[rows, 256 + px] = -wij
    b[rows] = wij * np.tile(log_t, n_px)
    k = n_px * n_img
    A[k, 128] = 1.0  # fix the curve's scale: g(128) = 0
    k += 1
    for zz in range(1, 255):
        A[k, zz - 1 : zz + 2] = smoothness * w[zz] * np.array([1.0, -2.0, 1.0])
        k += 1
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:256], sol[256:]


def debevec_response(
    images: list[np.ndarray],
    times: np.ndarray,
    samples: int = 400,
    smoothness: float = 50.0,
    seed: int = 0,
    outlier_rounds: int = 2,
) -> np.ndarray:
    """Recover g(z) = ln E + ln t per channel. Returns array of shape (256, 3).

    Debevec's solve assumes a static scene. Sample pixels that land on a moving
    person or car break that assumption and bend the curve, so after each solve
    we drop samples whose exposures disagree about their radiance and re-solve.
    """
    rng = np.random.default_rng(seed)
    idx = _sample_pixels(images, samples, rng)
    log_t = np.log(np.asarray(times, dtype=np.float64))
    w = hat_weight(np.arange(256)) + 1.0  # +1 so endpoints still get a tiny vote
    Z = np.stack([np.stack([im[..., c].ravel()[idx] for im in images], axis=1) for c in range(3)])
    keep = np.ones(idx.size, bool)
    for _ in range(outlier_rounds + 1):
        g = np.zeros((256, 3))
        resid = np.zeros(idx.size)
        for c in range(3):
            g[:, c], ln_e = _solve_channel(Z[c][keep], log_t, w, smoothness)
            # Residual of every sample (kept or not) under this curve.
            pred = g[Z[c], c] - log_t  # (n_px, n_img) estimates of ln E
            wt = hat_weight(Z[c])
            mean = (pred * wt).sum(1) / np.maximum(wt.sum(1), 1e-9)
            r = np.sqrt((wt * (pred - mean[:, None]) ** 2).sum(1) / np.maximum(wt.sum(1), 1e-9))
            resid = np.maximum(resid, r)
        thr = max(0.15, 3.0 * np.median(resid[keep]))
        new_keep = resid < thr
        if new_keep.sum() < 50 or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    # The top of the curve is barely constrained (near-clipped pixels get ~zero
    # weight) and in a desert bracket it shoots upward, tinting bright sand.
    # Replace it with a straight-line continuation of the well-measured part.
    hi = 225
    z = np.arange(256)[:, None]
    slope_hi = (g[hi] - g[hi - 15]) / 15.0
    g = np.where(z > hi, g[hi] + slope_hi * (z - hi), g)
    # Enforce a monotonic curve.
    g = np.maximum.accumulate(g, axis=0)
    # Each channel was solved with its own free offset (g(128) = 0), which acts
    # like a random white-balance gain and tints the result. Phone JPEGs are
    # already white balanced, so pin every channel to the sRGB curve over the
    # mid-tones, where the solve is best constrained.
    ref = gamma_response()[:, 0]
    mid = slice(64, 193)
    g += (ref[mid, None] - g[mid]).mean(axis=0, keepdims=True)
    return g
