"""Homography estimation: normalised DLT + RANSAC, written from scratch.

``cv2.findHomography`` can be swapped in (``use_opencv=True``) to compare.
"""
import cv2
import numpy as np


def _normalise(pts):
    """Hartley normalisation: centroid at origin, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform from >= 4 correspondences (maps src -> dst)."""
    s, Ts = _normalise(src.astype(np.float64))
    d, Td = _normalise(dst.astype(np.float64))
    n = len(s)
    A = np.zeros((2 * n, 9))
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    A[0::2, 0:3] = np.c_[-x, -y, -np.ones(n)]
    A[0::2, 6:9] = np.c_[u * x, u * y, u]
    A[1::2, 3:6] = np.c_[-x, -y, -np.ones(n)]
    A[1::2, 6:9] = np.c_[v * x, v * y, v]
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ph[:, :2] / ph[:, 2:3]
    return np.nan_to_num(out, nan=1e12, posinf=1e12, neginf=-1e12)


def ransac_homography(src, dst, thresh=4.0, confidence=0.995, max_iters=5000,
                      seed=0, use_opencv=False):
    """Robustly fit H (src -> dst). Returns (H, inlier_mask) or (None, mask)."""
    n = len(src)
    if n < 4:
        return None, np.zeros(n, bool)
    if use_opencv:
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh,
                                     maxIters=max_iters, confidence=confidence)
        return H, (mask.ravel().astype(bool) if mask is not None else np.zeros(n, bool))

    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    iters, i = max_iters, 0
    while i < iters:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        try:
            H = dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(H)):
            continue
        with np.errstate(invalid="ignore"):
            err = np.linalg.norm(project(H, src) - dst, axis=1)
        inl = err < thresh
        if inl.sum() > best.sum():
            best = inl
            # adaptive number of iterations from the current inlier ratio
            w = inl.mean()
            denom = np.log(max(1 - w ** 4, 1e-12))
            iters = min(max_iters, int(np.ceil(np.log(1 - confidence) / denom)) if denom < 0 else 0)
    if best.sum() < 4:
        return None, best
    H = dlt(src[best], dst[best])  # refit on all inliers
    inl = np.linalg.norm(project(H, src) - dst, axis=1) < thresh
    if inl.sum() >= 4:
        H, best = dlt(src[inl], dst[inl]), inl
    return H, best
