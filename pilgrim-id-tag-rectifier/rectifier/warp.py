"""Homography rectification: map the detected quad onto a flat, fronto-parallel rectangle."""
from __future__ import annotations

import cv2
import numpy as np

# ISO/IEC 7810 ID-1 (bank card / national ID card): 85.60 x 53.98 mm.
ID1_ASPECT = 85.60 / 53.98


def estimate_size(corners: np.ndarray, out_long: int = 1000, snap_id1: bool = True,
                  snap_tol: float = 0.08) -> tuple[int, int]:
    """Choose the output (width, height) from the quad's edge lengths.

    The edge-length ratio is only an approximation of the true aspect ratio under
    perspective (a proper estimate needs the camera intrinsics), so if it is
    within `snap_tol` of the ID-1 card ratio we snap to the exact ID-1 ratio.
    """
    tl, tr, br, bl = corners.astype(np.float64)
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    aspect = w / max(h, 1e-6)
    if snap_id1:
        if abs(aspect - ID1_ASPECT) / ID1_ASPECT < snap_tol:
            aspect = ID1_ASPECT
        elif abs(aspect - 1 / ID1_ASPECT) * ID1_ASPECT < snap_tol:
            aspect = 1 / ID1_ASPECT
    if aspect >= 1:
        return out_long, int(round(out_long / aspect))
    return int(round(out_long * aspect)), out_long


def homography(corners: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(corners.astype(np.float32), dst)


def rectify(img: np.ndarray, corners: np.ndarray, size: tuple[int, int] | None = None,
            inset: int = 0, **size_kw) -> np.ndarray:
    """Warp the quad to a flat rectangle. `inset` trims a few pixels of background at the border."""
    if size is None:
        size = estimate_size(corners, **size_kw)
    H = homography(corners, size)
    out = cv2.warpPerspective(img, H, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if inset > 0:
        out = out[inset:-inset, inset:-inset]
    return out
