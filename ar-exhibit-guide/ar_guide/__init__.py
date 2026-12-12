"""Minimal marker-based AR guide for museum labels and campus exhibits.

Pipeline: camera calibration -> marker detection (ArUco or a custom printed
image target via homography) -> solvePnP pose -> 2D info overlay anchored to
the marker plane.
"""

from .calibration import CameraModel, calibrate_charuco, calibrate_chessboard, make_charuco_board
from .content import Exhibit, ExhibitCatalog
from .pose import MarkerPose, PoseEstimator, PoseTracker
from .overlay import OverlayRenderer

__all__ = [
    "CameraModel",
    "calibrate_charuco",
    "calibrate_chessboard",
    "make_charuco_board",
    "Exhibit",
    "ExhibitCatalog",
    "MarkerPose",
    "PoseEstimator",
    "PoseTracker",
    "OverlayRenderer",
]
