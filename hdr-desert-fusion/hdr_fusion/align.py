"""Median Threshold Bitmap (MTB) alignment, after Ward (2003).

Handheld brackets drift by a few pixels. MTB is exposure invariant: each image
is thresholded at the same *rank* (percentile), so a dark and a bright exposure
produce nearly the same bitmap. We search translations coarse-to-fine.

Desert tweak: in a bright frame most pixels (sky, sand) are clipped at 255, so
its plain median is 255 and Ward's bitmap becomes useless. We instead pick the
percentile in the middle of the rank range that is unclipped in *both* frames,
and align each frame to its neighbour, chaining toward the reference.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _bitmaps(gray: np.ndarray, q: float = 0.5, noise: int = 4) -> tuple[np.ndarray, np.ndarray]:
    thr = np.quantile(gray, q)
    tb = gray > thr
    eb = np.abs(gray.astype(np.int16) - thr) > noise  # exclude pixels too close to the threshold
    return tb, eb


def shared_quantile(a: np.ndarray, b: np.ndarray, lo: int = 5, hi: int = 250) -> float:
    """Percentile that falls in the well-exposed part of both images."""
    lo_rank = max((a <= lo).mean(), (b <= lo).mean())
    hi_rank = min((a < hi).mean(), (b < hi).mean())
    if hi_rank <= lo_rank:  # no overlap: fall back to Ward's median
        return 0.5
    return float(0.5 * (lo_rank + hi_rank))


def _shift(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(arr)
    h, w = arr.shape[:2]
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    out[yd, xd] = arr[ys, xs]
    return out


_NEIGHBOURS = [(ox, oy) for ox in (-1, 0, 1) for oy in (-1, 0, 1)]


def mtb_offset(ref: np.ndarray, img: np.ndarray, max_bits: int = 5) -> tuple[int, int]:
    """Return (dx, dy) that moves `img` onto `ref`. Search range is ±(2**max_bits - 1) px."""
    g_ref, g_img = _gray(ref), _gray(img)
    q = shared_quantile(g_ref, g_img)
    levels = [(g_ref, g_img)]
    for _ in range(max_bits - 1):
        a, b = levels[-1]
        if min(a.shape) < 32:
            break
        levels.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    dx = dy = 0
    for a, b in reversed(levels):
        dx, dy = dx * 2, dy * 2
        tb_a, eb_a = _bitmaps(a, q)
        tb_b, eb_b = _bitmaps(b, q)
        best, best_err = (dx, dy), None
        # Centre first, and only move on a strict improvement: coarse levels of a
        # mostly clipped frame often tie, and a tie must not drift the estimate.
        for ox, oy in sorted(_NEIGHBOURS, key=lambda o: abs(o[0]) + abs(o[1])):
            cx, cy = dx + ox, dy + oy
            valid = eb_a & _shift(eb_b, cx, cy)
            # Normalise by the compared area: otherwise large shifts "win" just by
            # pushing clipped/empty border pixels out of the comparison.
            err = float((tb_a ^ _shift(tb_b, cx, cy))[valid].sum()) / max(1, int(valid.sum()))
            if best_err is None or err < best_err - 1e-6:
                best, best_err = (cx, cy), err
        dx, dy = best
    return dx, dy


def align_bracket(images: list[np.ndarray], ref_index: int | None = None) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Align every exposure to the reference (middle exposure by default)."""
    if ref_index is None:
        ref_index = len(images) // 2
    n = len(images)
    offsets: list[tuple[int, int]] = [(0, 0)] * n
    # Chain outward from the reference: each frame is aligned to its already-aligned
    # neighbour, which is only 1-2 EV away and so shares many unclipped pixels.
    for step in (-1, 1):
        i = ref_index + step
        while 0 <= i < n:
            nb = i - step
            dx, dy = mtb_offset(images[nb], images[i])
            ndx, ndy = offsets[nb]
            offsets[i] = (dx + ndx, dy + ndy)
            i += step
    out = []
    for img, (dx, dy) in zip(images, offsets):
        if dx == 0 and dy == 0:
            out.append(img.copy())
            continue
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE))
    return out, offsets
