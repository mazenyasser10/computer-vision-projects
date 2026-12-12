"""Corner ordering, homography estimation (DLT) and perspective warping."""

from __future__ import annotations

import cv2
import numpy as np

# Physical aspect ratios (long side / short side) for common targets.
ASPECT_PRESETS = {
    "a4": 297.0 / 210.0,
    "letter": 11.0 / 8.5,
    "id": 85.60 / 53.98,  # ISO/IEC 7810 ID-1: national ID, bank card, student card
}


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return the 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Points are sorted clockwise by angle around their centroid, then rotated so
    the point with the smallest x+y comes first. Unlike the common sum/diff
    trick this stays correct when the page is rotated close to 45 degrees.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])  # image y points down -> clockwise
    pts = pts[np.argsort(ang)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def _normalize(pts: np.ndarray):
    """Hartley normalization: zero mean, average distance sqrt(2)."""
    mean = pts.mean(axis=0)
    d = np.sqrt(((pts - mean) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Estimate H (dst ~ H @ src) with the normalized Direct Linear Transform.

    Implemented by hand for the course write-up; `rectify` can use either this
    or cv2.getPerspectiveTransform and the two agree to numerical precision.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise ValueError("need at least 4 correspondences")
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def output_size(corners: np.ndarray, aspect: str | float | None = "auto",
                image_shape=None) -> tuple[int, int]:
    """Pick the (width, height) of the rectified output.

    aspect:
      "auto"  (default) estimate the true ratio from the perspective
              (estimate_aspect); falls back to measured sides if degenerate
      None / "measured"  use the longest opposite edges as-is
      "a4" | "letter" | "id" | number  known physical long/short ratio,
              orientation taken from the measured sides
    """
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if aspect == "auto":
        r = estimate_aspect(corners, image_shape) if image_shape is not None else None
        if r is not None:
            if w >= h:
                h = w / r
            else:
                w = h * r
        return int(round(w)), int(round(h))
    if aspect is not None and aspect != "measured":
        r = ASPECT_PRESETS[aspect.lower()] if isinstance(aspect, str) else float(aspect)
        if w >= h:
            h = w / r
        else:
            w = h / r
    return int(round(w)), int(round(h))


def rectify(image: np.ndarray, corners: np.ndarray, aspect="auto", use_dlt: bool = False,
            size: tuple[int, int] | None = None):
    """Warp the quadrilateral `corners` of `image` to a flat, upright rectangle.

    Returns (warped, H).
    """
    corners = order_corners(corners)
    w, h = size or output_size(corners, aspect, image.shape)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    if use_dlt:
        H = homography_dlt(corners, dst)
    else:
        H = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, H


def quad_area(corners: np.ndarray) -> float:
    return float(cv2.contourArea(order_corners(corners).astype(np.float32)))


def estimate_aspect(corners: np.ndarray, image_shape) -> float | None:
    """Estimate the true width/height ratio of a photographed rectangle.

    Zhang & He, "Whiteboard scanning and image enhancement" (2007): assuming
    square pixels and the principal point at the image centre, the 4 corners
    determine the focal length and hence the real aspect ratio, undoing the
    foreshortening that makes the measured side lengths wrong. Returns None
    when the configuration is degenerate (e.g. nearly fronto-parallel with
    unreliable focal length), so callers can fall back to measured sides.
    """
    tl, tr, br, bl = order_corners(corners).astype(np.float64)
    h, w = image_shape[:2]
    c = np.array([w / 2.0, h / 2.0])
    m1, m2, m3, m4 = (np.r_[p - c, 1.0] for p in (tl, tr, bl, br))
    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    if abs(n2[2]) < 1e-3 or abs(n3[2]) < 1e-3:
        # (near) fronto-parallel: no perspective, measured ratio is already right
        return float(np.linalg.norm(tr - tl) / np.linalg.norm(bl - tl))
    f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
    if not np.isfinite(f2) or f2 <= 0:
        return None
    f = np.sqrt(f2)
    if not (0.3 * max(w, h) < f < 10 * max(w, h)):  # implausible phone focal length
        return None
    A = np.diag([1 / f2, 1 / f2, 1.0])
    r = float(np.sqrt((n2 @ A @ n2) / (n3 @ A @ n3)))
    # The estimate is sensitive to corner noise when perspective is weak. Clamp it
    # to within 35% of the naively measured ratio so a few pixels of corner error
    # can never produce a wildly stretched page.
    meas = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / \
           (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    return float(np.clip(r, meas / 1.35, meas * 1.35))
