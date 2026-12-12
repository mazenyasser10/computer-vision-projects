"""One-time camera calibration with a printed ChArUco board.

A ChArUco board (chessboard with ArUco markers in the white squares) is used
instead of a plain chessboard because every corner is uniquely identified, so
partially visible or occluded boards still give usable views. That matters
when you calibrate a phone camera by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# Board defaults: fits on A4 at 100 % print scale (7 x 5 squares of 35 mm).
DEFAULT_BOARD = dict(squares_x=7, squares_y=5, square_m=0.035, marker_m=0.026,
                     dictionary="DICT_4X4_50")


def get_dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_charuco_board(squares_x=7, squares_y=5, square_m=0.035, marker_m=0.026,
                       dictionary="DICT_4X4_50"):
    return cv2.aruco.CharucoBoard((squares_x, squares_y), square_m, marker_m,
                                  get_dictionary(dictionary))


@dataclass
class CameraModel:
    """Pinhole intrinsics + distortion, saved/loaded as JSON."""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    rms: float | None = None
    source: str = "unknown"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 65.0) -> "CameraModel":
        """Rough intrinsics when no calibration exists yet (typical phone ~65 deg).

        Pose *direction* stays usable, but distances will be off by the focal
        length error, so calibrate before reporting any numbers.
        """
        f = (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
        return cls(K, np.zeros(5), (width, height), source=f"guessed from hfov={hfov_deg}")

    def scaled_to(self, width: int, height: int) -> "CameraModel":
        """Rescale intrinsics if the video resolution differs from calibration."""
        w0, h0 = self.image_size
        if (w0, h0) == (width, height):
            return self
        sx, sy = width / w0, height / h0
        if abs(sx - sy) > 1e-3:
            raise ValueError(
                f"Aspect ratio changed ({w0}x{h0} -> {width}x{height}); recalibrate at this resolution")
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return CameraModel(K, self.dist.copy(), (width, height), self.rms,
                           self.source + f" (scaled from {w0}x{h0})")

    def save(self, path: str | Path) -> None:
        data = dict(K=self.K.tolist(), dist=np.asarray(self.dist).ravel().tolist(),
                    image_size=list(self.image_size), rms=self.rms, source=self.source,
                    **self.extra)
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CameraModel":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["K"], dtype=np.float64), np.array(d["dist"], dtype=np.float64),
                   tuple(d["image_size"]), d.get("rms"), d.get("source", str(path)))


def detect_charuco(gray: np.ndarray, board) -> tuple[np.ndarray | None, np.ndarray | None]:
    detector = cv2.aruco.CharucoDetector(board)
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    return ch_corners, ch_ids


def calibrate_charuco(images: Iterable[np.ndarray], board=None, min_corners: int = 8,
                      verbose: bool = False) -> CameraModel:
    """Calibrate from views of a ChArUco board.

    Each view needs >= ``min_corners`` interpolated chessboard corners. Aim
    for 15-30 views with the board tilted in different directions and
    covering the whole frame, including the corners of the image (that is
    where lens distortion shows).
    """
    board = board or make_charuco_board(**DEFAULT_BOARD)
    obj_pts, img_pts, size, used = [], [], None, 0
    board_corners = board.getChessboardCorners()
    for i, img in enumerate(images):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        corners, ids = detect_charuco(gray, board)
        n = 0 if ids is None else len(ids)
        if verbose:
            print(f"view {i}: {n} ChArUco corners")
        if n < min_corners:
            continue
        obj_pts.append(board_corners[ids.ravel()].astype(np.float32))
        img_pts.append(corners.reshape(-1, 2).astype(np.float32))
        used += 1
    if used < 4:
        raise RuntimeError(f"Only {used} usable views; need at least 4 (15+ recommended)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return CameraModel(K, dist.ravel(), size, float(rms), source="charuco",
                       extra=dict(views_used=used))


def calibrate_chessboard(images: Iterable[np.ndarray], pattern=(9, 6), square_m: float = 0.025,
                         verbose: bool = False) -> CameraModel:
    """Classic chessboard calibration (``pattern`` = inner corners per row, column).

    Works with OpenCV's sample left01..left14.jpg photos (9x6 inner corners),
    which ``download_samples.py`` fetches, so you can try calibration on real
    camera images before printing anything.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for i, img in enumerate(images):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if verbose:
            print(f"view {i}: {'found' if ok else 'no board'}")
        if not ok:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 4:
        raise RuntimeError(f"Only {len(obj_pts)} usable views; need at least 4")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return CameraModel(K, dist.ravel(), size, float(rms), source="chessboard",
                       extra=dict(views_used=len(obj_pts)))


def load_opencv_yaml(path: str | Path, image_size: tuple[int, int]) -> CameraModel:
    """Read an OpenCV FileStorage calibration (camera_matrix / distortion_coefficients)."""
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("distortion_coefficients").mat()
    fs.release()
    if K is None:
        raise ValueError(f"No camera_matrix in {path}")
    return CameraModel(K.astype(np.float64), dist.ravel().astype(np.float64), image_size,
                       source=str(path))
