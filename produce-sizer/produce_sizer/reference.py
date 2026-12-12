"""Reference object on the measurement plane -> image-to-plane mapping.

The reference fixes the metric scale and the plane's pose. Two options:

* ArUco marker (recommended): printed DICT_4X4_50 marker of known side
  length, detected automatically with sub-pixel corners.
* Any rectangle of known size (e.g. an ID-1 bank/ID card 85.60 x 53.98 mm)
  given as 4 clicked/typed image corners.

Plane frame: origin at the reference's top-left corner, X to the right,
Y down, units in millimetres, Z = 0 on the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import CameraModel

ARUCO_DICT = cv2.aruco.DICT_4X4_50
ID1_CARD_MM = (85.60, 53.98)  # ISO/IEC 7810 ID-1 (bank cards, most ID cards)


@dataclass
class PlaneReference:
    H: np.ndarray                    # 3x3, undistorted image px -> plane mm
    image_pts: np.ndarray            # 4x2 reference corners in the (undistorted) image
    plane_pts: np.ndarray            # 4x2 same corners in plane mm
    camera_height_mm: float | None = None  # distance from camera centre to plane
    camera_xy_mm: np.ndarray | None = None  # foot of the camera on the plane (mm)
    tilt_deg: float | None = None    # angle between optical axis and plane normal
    reproj_px: float | None = None   # PnP reprojection error of the 4 corners
    kind: str = "aruco"
    extra: dict = field(default_factory=dict)

    def img_to_plane(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def plane_to_img(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.linalg.inv(self.H)).reshape(-1, 2)


def make_marker_image(marker_id: int = 0, side_px: int = 800, border_px: int = 100) -> np.ndarray:
    """Printable marker with a white quiet zone."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    m = cv2.aruco.generateImageMarker(d, marker_id, side_px)
    return cv2.copyMakeBorder(m, border_px, border_px, border_px, border_px,
                              cv2.BORDER_CONSTANT, value=255)


def detect_aruco(gray: np.ndarray, marker_id: int | None = None) -> np.ndarray | None:
    """Return 4x2 corners (TL, TR, BR, BL) of the chosen / largest marker."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    ids = ids.ravel()
    cands = [c.reshape(4, 2) for c, i in zip(corners, ids) if marker_id is None or i == marker_id]
    if not cands:
        return None
    return max(cands, key=lambda c: cv2.contourArea(c.astype(np.float32))).astype(np.float64)


def _rect_plane_pts(w_mm: float, h_mm: float) -> np.ndarray:
    return np.array([[0, 0], [w_mm, 0], [w_mm, h_mm], [0, h_mm]], np.float64)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (image coordinates)."""
    pts = np.asarray(pts, np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]          # clockwise from ~-180deg (left)
    # rotate so the first point is the one with smallest x+y (top-left)
    k = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -k, axis=0)


def build_reference(
    image_pts: np.ndarray,
    w_mm: float,
    h_mm: float,
    camera: CameraModel | None,
    kind: str,
) -> PlaneReference:
    """Homography + (if calibrated) camera pose from 4 reference corners.

    image_pts must be in *undistorted* image coordinates when a camera model
    is given (the pipeline undistorts the photo first).
    """
    image_pts = np.asarray(image_pts, np.float64).reshape(4, 2)
    plane_pts = _rect_plane_pts(w_mm, h_mm)
    ref = PlaneReference(H=np.eye(3), image_pts=image_pts, plane_pts=plane_pts, kind=kind)

    if camera is None:
        # Pure projective mapping; no pose, no height correction possible.
        ref.H = cv2.getPerspectiveTransform(image_pts.astype(np.float32), plane_pts.astype(np.float32))
        return ref

    obj = np.hstack([plane_pts, np.zeros((4, 1))])
    # IPPE: analytic planar PnP, robust for 4 coplanar points.
    ok, rvec, tvec = cv2.solvePnP(obj, image_pts, camera.K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed for the reference object")
    rvec, tvec = cv2.solvePnPRefineLM(obj, image_pts, camera.K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)

    # Plane (Z=0) -> image homography: K [r1 r2 t]; invert for image -> plane.
    G = camera.K @ np.column_stack([R[:, 0], R[:, 1], tvec.ravel()])
    H = np.linalg.inv(G)
    ref.H = H / H[2, 2]

    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera.K, None)
    ref.reproj_px = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - image_pts) ** 2, axis=1))))

    C = (-R.T @ tvec).ravel()            # camera centre in plane frame
    ref.camera_height_mm = float(abs(C[2]))
    ref.camera_xy_mm = C[:2].copy()
    optical_axis_in_plane = R.T @ np.array([0, 0, 1.0])
    ref.tilt_deg = float(np.degrees(np.arccos(min(1.0, abs(optical_axis_in_plane[2])))))
    return ref


def aruco_reference(gray_undist: np.ndarray, marker_mm: float, camera: CameraModel | None,
                    marker_id: int | None = None) -> PlaneReference | None:
    corners = detect_aruco(gray_undist, marker_id)
    if corners is None:
        return None
    return build_reference(corners, marker_mm, marker_mm, camera, kind="aruco")


def click_corners(image: np.ndarray, window: str = "click 4 reference corners") -> np.ndarray:
    """Interactive: click the 4 corners of the reference rectangle (any order)."""
    pts: list[tuple[int, int]] = []
    vis = image.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            cv2.circle(vis, (x, y), 6, (0, 0, 255), -1)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while len(pts) < 4:
        cv2.imshow(window, vis)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyWindow(window)
    if len(pts) != 4:
        raise RuntimeError("Need exactly 4 clicks")
    return order_corners(np.array(pts, np.float64))
