"""One-time camera calibration from chessboard photos (Zhang's method)."""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class CameraModel:
    K: np.ndarray            # 3x3 intrinsic matrix
    dist: np.ndarray         # distortion coefficients (k1, k2, p1, p2, k3)
    image_size: tuple[int, int]  # (width, height) the calibration was done at
    rms: float = float("nan")    # RMS reprojection error in pixels

    def save(self, path: str | Path) -> None:
        data = {
            "K": self.K.tolist(),
            "dist": self.dist.ravel().tolist(),
            "image_size": list(self.image_size),
            "rms": self.rms,
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CameraModel":
        data = json.loads(Path(path).read_text())
        return cls(
            K=np.array(data["K"], dtype=np.float64),
            dist=np.array(data["dist"], dtype=np.float64).reshape(-1, 1),
            image_size=tuple(data["image_size"]),
            rms=float(data.get("rms", float("nan"))),
        )

    def scaled_to(self, width: int, height: int) -> "CameraModel":
        """Adapt K if the photo was resized relative to the calibration images.

        Only valid for a uniform resize of the same sensor crop (same aspect).
        """
        w0, h0 = self.image_size
        if (w0, h0) == (width, height):
            return self
        sx, sy = width / w0, height / h0
        if abs(sx - sy) > 0.01:
            raise ValueError(
                f"Photo size {width}x{height} has a different aspect ratio than "
                f"the calibration images {w0}x{h0}; recalibrate at this resolution."
            )
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return CameraModel(K, self.dist.copy(), (width, height), self.rms)


def find_chessboard(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return sub-pixel inner-corner locations (N,1,2) or None."""
    ok, corners = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    )
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if not ok:
            return None
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return corners.astype(np.float32)


def calibrate_from_images(
    paths: list[str],
    pattern: tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
    verbose: bool = True,
) -> CameraModel:
    """Calibrate from chessboard photos.

    pattern: number of *inner* corners (columns, rows).
    square_mm: printed square size; only matters for extrinsics, not for K.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square_mm

    obj_pts, img_pts, size = [], [], None
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            if verbose:
                print(f"  skip (unreadable): {p}")
            continue
        if size is None:
            size = (img.shape[1], img.shape[0])
        elif size != (img.shape[1], img.shape[0]):
            if verbose:
                print(f"  skip (different resolution): {p}")
            continue
        corners = find_chessboard(img, pattern)
        if corners is None:
            if verbose:
                print(f"  no board found: {p}")
            continue
        obj_pts.append(objp)
        img_pts.append(corners)
        if verbose:
            print(f"  ok: {p}")

    if len(obj_pts) < 3:
        raise RuntimeError(
            f"Only {len(obj_pts)} usable chessboard views; need at least 3 (10-20 recommended)."
        )
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return CameraModel(K=K, dist=dist, image_size=size, rms=float(rms))


def calibrate_from_glob(pattern_glob: str, **kw) -> CameraModel:
    paths = sorted(glob.glob(pattern_glob))
    if not paths:
        raise FileNotFoundError(f"No images match {pattern_glob!r}")
    return calibrate_from_images(paths, **kw)
