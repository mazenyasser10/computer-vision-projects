"""Stretch goal: simple ghost removal for slight motion between exposures.

Idea (reference-based rejection, in the spirit of Grosch 2006 / Khan 2006):
pick the middle exposure as the reference. Convert every exposure to log
radiance with the recovered response. Where a pixel is well exposed in both
the reference and exposure j, the two radiance estimates should agree up to
noise. Large disagreement means something moved, so exposure j gets weight 0
there and the merge falls back to the reference for that region.
"""
from __future__ import annotations

import cv2
import numpy as np

from .crf import hat_weight


def _log_radiance(img: np.ndarray, t: float, response: np.ndarray) -> np.ndarray:
    g = response[img.reshape(-1, 3), np.arange(3)].reshape(img.shape)
    return (g - np.log(t)).mean(axis=2)


def _predict_pixels(log_e: np.ndarray, t: float, response: np.ndarray) -> np.ndarray:
    """Invert the response: what 8-bit value would exposure `t` record for radiance E?"""
    out = np.empty(log_e.shape)
    for c in range(3):
        g = response[:, c]
        out[..., c] = np.interp(log_e[..., c] + np.log(t), g, np.arange(256))
    return out


def ghost_weights(
    images: list[np.ndarray],
    times: np.ndarray,
    response: np.ndarray,
    ref_index: int | None = None,
    threshold: float = 0.5,
    min_weight: float = 20.0,
    pixel_threshold: float = 20.0,
    dilate: int = 7,
    feather: int = 9,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return per-exposure weight maps in [0, 1] and the raw ghost masks.

    Two tests, both against the reference frame:
    * both pixels well exposed and their log radiances differ by > `threshold`
      (0.5 is about a 1.65x mismatch, well above mid-tone noise);
    * the reference is well exposed, so we can predict what exposure j should
      have recorded, and the recorded 8-bit value is off by more than
      max(`pixel_threshold`, half the predicted value).
      This catches a dark object that is crushed to black in a short exposure.
    """
    if ref_index is None:
        ref_index = len(images) // 2
    ref = images[ref_index]
    ref_lr = _log_radiance(ref, times[ref_index], response)
    g_ref = response[ref.reshape(-1, 3), np.arange(3)].reshape(ref.shape) - np.log(times[ref_index])
    ref_ok = hat_weight(ref).min(axis=2) > min_weight
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
    weights, masks = [], []
    for j, img in enumerate(images):
        if j == ref_index:
            weights.append(np.ones(img.shape[:2], np.float64))
            masks.append(np.zeros(img.shape[:2], bool))
            continue
        lr = _log_radiance(img, times[j], response)
        ok = ref_ok & (hat_weight(img).min(axis=2) > min_weight)
        diff = np.abs(lr - ref_lr)
        # Robust to a small global CRF error: remove the median offset first.
        if ok.any():
            diff = np.abs(lr - ref_lr - np.median((lr - ref_lr)[ok]))
        ghost = ok & (diff > threshold)
        pred = _predict_pixels(g_ref, times[j], response)
        pix_err = np.abs(pred - img.astype(np.float64)).mean(axis=2)
        # Relative test so a dark figure in a dark frame (pred 50, got 6) still counts.
        ghost |= ref_ok & (pix_err > np.maximum(pixel_threshold, 0.5 * pred.mean(axis=2)))
        ghost = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ghost = cv2.dilate(ghost, kernel).astype(bool)
        w = 1.0 - ghost.astype(np.float64)
        if feather > 1:
            w = cv2.GaussianBlur(w, (feather | 1, feather | 1), 0)
        w = np.minimum(w, 1.0 - ghost.astype(np.float64))  # keep the core fully rejected
        weights.append(w)
        masks.append(ghost)
    return weights, masks
