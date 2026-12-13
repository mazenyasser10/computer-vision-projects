"""Pixel-to-millimetre calibration from a reference object in the frame.

Default reference: an ArUco marker (DICT_4X4_50) printed at a known side length.
It is flat, unambiguous and easy to detect, unlike using a coin as the reference
(which would make the reference itself a classification problem).
"""

from dataclasses import dataclass

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50


@dataclass
class Calibration:
    px_per_mm: float
    # Polygon (4x2) of the reference object, so detections on it can be ignored.
    reference_polygon: np.ndarray | None = None


def calibrate_with_aruco(image_bgr: np.ndarray, marker_side_mm: float) -> Calibration:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        raise ValueError(
            "No ArUco reference marker found. Put the printed marker in the frame "
            "or pass --px-per-mm."
        )
    quad = corners[0].reshape(4, 2)
    # Mean side length in pixels (robust to mild perspective).
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    return Calibration(px_per_mm=float(sides.mean()) / marker_side_mm, reference_polygon=quad)


def make_marker(side_px: int, marker_id: int = 0) -> np.ndarray:
    """Return a single-channel ArUco marker image (used to print or to synthesise)."""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    return cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
