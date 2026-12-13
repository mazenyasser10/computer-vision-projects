"""One-time camera calibration (lens distortion) from chessboard photos.

Wide-angle CCTV / phone lenses bend straight bay lines. Calibrating once and undistorting every
frame keeps the bay polygons aligned with the painted lines across the whole image.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def calibrate_from_chessboard(
    image_paths: list[str],
    pattern: tuple[int, int] = (9, 6),
    square_size: float = 1.0,
) -> dict:
    """Run Zhang's method on chessboard photos. ``pattern`` = inner corners (cols, rows)."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square_size
    obj_pts, img_pts, size, used = [], [], None, []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_pts.append(objp)
        img_pts.append(corners)
        used.append(p)
    if len(obj_pts) < 3:
        raise RuntimeError(f"Chessboard found in only {len(obj_pts)} images; need at least 3 (10-20 is better).")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return {
        "image_size": list(size),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "rms_reprojection_error": float(rms),
        "images_used": used,
    }


def save_calibration(path: str | Path, calib: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(calib, indent=2))


class Undistorter:
    """Precomputes the remap tables once, then undistorts each frame cheaply."""

    def __init__(self, calib_path: str | Path, frame_size: tuple[int, int]):
        c = json.loads(Path(calib_path).read_text())
        K = np.array(c["camera_matrix"], dtype=np.float64)
        dist = np.array(c["dist_coeffs"], dtype=np.float64)
        cw, ch = c["image_size"]
        w, h = frame_size
        if (cw, ch) != (w, h):  # calibration done at another resolution: scale intrinsics
            K = K.copy()
            K[0] *= w / cw
            K[1] *= h / ch
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)
