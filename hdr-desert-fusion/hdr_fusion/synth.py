"""Synthetic desert exposure brackets with known ground-truth radiance.

Lets the whole pipeline be scored against a known radiance map, which real
brackets cannot provide. The scene mimics the brief: blinding sky and sun, sunlit sand, and a
deep shadow under a rock overhang with a dark doorway and a textured sign.
"""
from __future__ import annotations

import cv2
import numpy as np

from .crf import srgb_to_linear  # noqa: F401  (documents the inverse of _camera_curve)


def _noise_texture(h: int, w: int, rng: np.random.Generator, scale: int) -> np.ndarray:
    small = rng.random((max(2, h // scale), max(2, w // scale)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def desert_radiance(h: int = 360, w: int = 540, seed: int = 0) -> np.ndarray:
    """Linear BGR radiance map (arbitrary units) spanning ~6 orders of magnitude."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    E = np.zeros((h, w, 3))
    horizon = int(0.42 * h)

    # Sky: bright, bluer at the top, near-white at the horizon.
    t = yy / horizon
    sky = np.stack([30 - 8 * t, 26 - 4 * t, 20 + 2 * t], axis=-1)  # BGR
    E[:horizon] = sky[:horizon]

    # Sun with a glow.
    sy, sx = 0.12 * h, 0.78 * w
    r = np.hypot(yy - sy, xx - sx)
    glow = 400 * np.exp(-r / (0.05 * w))
    E += glow[..., None] * (yy < horizon)[..., None] * np.array([0.8, 0.95, 1.0])
    E[r < 0.03 * w] = 8000.0

    # Sunlit sand with dune ripples and grain.
    sand = np.array([5.0, 8.0, 10.0])
    ripples = 1 + 0.15 * np.sin(xx / 7 + 3 * np.sin(yy / 23)) + 0.2 * (_noise_texture(h, w, rng, 6) - 0.5)
    E[horizon:] = sand * ripples[horizon:, :, None]

    # Rock overhang casting deep shadow on the left.
    rock_top, rock_bot = int(0.22 * h), int(0.95 * h)
    rock_r = int(0.48 * w)
    rock = (yy >= rock_top) & (yy < rock_bot) & (xx < rock_r - 0.25 * (yy - rock_top))
    rock_tex = 0.25 * (0.7 + 0.6 * _noise_texture(h, w, rng, 4))
    E[rock] = (np.array([0.6, 0.8, 1.0]) * rock_tex[..., None])[rock]

    # Doorway: very dark, with a faint inscription only a merge can recover.
    dy0, dy1, dx0, dx1 = int(0.5 * h), int(0.85 * h), int(0.08 * w), int(0.2 * w)
    E[dy0:dy1, dx0:dx1] = 0.02
    for k in range(4):
        y = dy0 + 12 + 18 * k
        E[y : y + 6, dx0 + 8 : dx1 - 8] = 0.06

    # Shaded sign with a checker pattern (shadow detail test).
    sy0, sy1, sx0, sx1 = int(0.42 * h), int(0.62 * h), int(0.26 * w), int(0.36 * w)
    cy, cx = np.mgrid[sy0:sy1, sx0:sx1]
    checker = ((cy // 8 + cx // 8) % 2).astype(np.float64)
    E[sy0:sy1, sx0:sx1] = (0.08 + 0.25 * checker)[..., None] * np.array([0.5, 0.7, 1.0])

    # Sunlit building facade with window grid (highlight detail test).
    by0, by1, bx0, bx1 = int(0.25 * h), int(0.5 * h), int(0.6 * w), int(0.9 * w)
    E[by0:by1, bx0:bx1] = np.array([14.0, 18.0, 22.0])
    for y in range(by0 + 8, by1 - 12, 22):
        for x in range(bx0 + 8, bx1 - 12, 22):
            E[y : y + 12, x : x + 12] = np.array([9.0, 10.0, 11.0])
    return E.astype(np.float64)


def _camera_curve(lin: np.ndarray) -> np.ndarray:
    """sRGB OETF with a mild S-curve, like a phone's JPEG look."""
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.clip(c + 0.06 * np.sin(2 * np.pi * c) * c * (1 - c) * 4, 0, 1)


def add_walker(radiance: np.ndarray, frame: int, n_frames: int) -> np.ndarray:
    """Return a copy of the scene with a figure walking across the sunlit sand.

    The figure is at a different place in every frame; in the middle (reference)
    frame it sits at 55% of the width.
    """
    E = radiance.copy()
    h, w = E.shape[:2]
    cx = int(0.55 * w + (frame - n_frames // 2) * 0.06 * w)
    cy = int(0.78 * h)
    cv2.ellipse(E, (cx, cy), (10, 26), 0, 0, 360, (0.6, 0.5, 0.45), -1)
    cv2.circle(E, (cx, cy - 34), 9, (0.5, 0.45, 0.4), -1)
    return E


def render_bracket(
    radiance: np.ndarray,
    times: np.ndarray,
    noise: float = 0.003,
    max_shift: int = 0,
    moving_object: bool = False,
    seed: int = 1,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Render 8-bit exposures. Returns images and the true (dx, dy) shift of each.

    The middle exposure is never shifted. With `moving_object`, a figure walks
    across the sunlit sand, landing in a different place in each frame.
    """
    rng = np.random.default_rng(seed)
    h, w = radiance.shape[:2]
    n = len(times)
    ref = n // 2
    images, shifts = [], []
    for j, t in enumerate(times):
        E = add_walker(radiance, j, n) if moving_object else radiance.copy()
        dx = dy = 0
        if max_shift and j != ref:
            dx, dy = (int(v) for v in rng.integers(-max_shift, max_shift + 1, size=2))
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            E = cv2.warpAffine(E, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        lin = E * t
        lin = lin + rng.normal(0, noise, lin.shape) * np.sqrt(np.clip(lin, 0, 1) + 0.01)
        img = np.round(_camera_curve(lin) * 255).astype(np.uint8)
        images.append(img)
        shifts.append((dx, dy))
    return images, shifts


# Five exposures, 2 EV apart, centred so the middle frame exposes the sand well.
DEFAULT_TIMES = 0.05 * 4.0 ** np.arange(-2, 3)
