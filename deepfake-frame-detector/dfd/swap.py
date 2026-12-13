"""A classical face swap, used to make clearly licensed "fake" sample images.

Paste the face of ``src`` onto ``dst``: align with a similarity transform (from YuNet's
5 landmarks when available, else from the boxes), colour-match in LAB, then
Poisson-blend (cv2.seamlessClone) inside an elliptical mask.

This is the pre-GAN "FaceSwap" style of manipulation (FF++ has a learned variant of it).
It leaves blending seams and colour mismatches, so it is an easy test case, not a
substitute for real deepfake datasets.
"""
from __future__ import annotations

import cv2
import numpy as np

from .faces import Box


def _points(box: Box) -> np.ndarray:
    if box.landmarks is not None:
        return box.landmarks.astype(np.float32)
    x, y, w, h = box.x, box.y, box.w, box.h
    # rough eye / nose / mouth positions inside a frontal face box
    return np.float32([[x + .3 * w, y + .4 * h], [x + .7 * w, y + .4 * h], [x + .5 * w, y + .6 * h],
                       [x + .35 * w, y + .78 * h], [x + .65 * w, y + .78 * h]])


def _color_transfer(src: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = mask > 0
    for c in range(3):
        sm, ss = s[..., c][m].mean(), s[..., c][m].std() + 1e-6
        rm, rs = r[..., c][m].mean(), r[..., c][m].std() + 1e-6
        s[..., c] = (s[..., c] - sm) * (rs / ss) + rm
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def swap_face(src: np.ndarray, src_box: Box, dst: np.ndarray, dst_box: Box) -> np.ndarray:
    """Return a copy of ``dst`` with the face from ``src`` blended in."""
    M, _ = cv2.estimateAffinePartial2D(_points(src_box), _points(dst_box), method=cv2.LMEDS)
    if M is None:
        raise ValueError("could not align faces")
    H, W = dst.shape[:2]
    warped = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    mask = np.zeros((H, W), np.uint8)
    cx, cy = dst_box.x + dst_box.w // 2, dst_box.y + int(dst_box.h * 0.55)
    axes = (max(2, int(dst_box.w * 0.42)), max(2, int(dst_box.h * 0.52)))
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)
    # keep the mask inside the image so seamlessClone does not fail on edge faces
    mask[:2], mask[-2:], mask[:, :2], mask[:, -2:] = 0, 0, 0, 0
    if mask.sum() == 0:
        raise ValueError("face mask is empty")

    warped = _color_transfer(warped, dst, mask)
    x, y, w, h = cv2.boundingRect(mask)
    center = (x + w // 2, y + h // 2)
    return cv2.seamlessClone(warped, dst, mask, center, cv2.NORMAL_CLONE)
