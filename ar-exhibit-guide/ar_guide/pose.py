"""ArUco detection, solvePnP pose, and temporal tracking.

Coordinate convention (same as OpenCV's ArUco module): the marker frame has
its origin at the marker centre, x to the right, y up, z out of the marker
towards the viewer. ``rvec``/``tvec`` map marker coordinates into the camera
frame (x right, y down, z forward).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import CameraModel, get_dictionary


def square_object_points(length_m: float) -> np.ndarray:
    h = length_m / 2
    # Order matches ArUco corner order: top-left, top-right, bottom-right, bottom-left.
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def rect_object_points(width_m: float, height_m: float) -> np.ndarray:
    w, h = width_m / 2, height_m / 2
    return np.array([[-w, h, 0], [w, h, 0], [w, -h, 0], [-w, -h, 0]], dtype=np.float64)


@dataclass
class MarkerPose:
    key: str
    corners: np.ndarray          # (4, 2) image corners TL, TR, BR, BL
    rvec: np.ndarray             # (3,)
    tvec: np.ndarray             # (3,) metres
    size_m: tuple[float, float]  # physical (width, height)
    reproj_err: float = 0.0
    ambiguous: bool = False
    # Second IPPE solution for planar targets (the "flip" ambiguity).
    alternatives: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)
    predicted: bool = False      # True when held over from a previous frame

    @property
    def distance_m(self) -> float:
        return float(np.linalg.norm(self.tvec))

    def apparent_size_px(self) -> float:
        c = self.corners
        return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))

    def tilt_deg(self) -> float:
        """Angle between marker normal and the viewing ray (0 = facing the camera)."""
        R, _ = cv2.Rodrigues(self.rvec)
        normal = R[:, 2]
        ray = -self.tvec / (np.linalg.norm(self.tvec) + 1e-12)
        return float(np.degrees(np.arccos(np.clip(normal @ ray, -1, 1))))


def solve_planar_pose(obj_pts: np.ndarray, img_pts: np.ndarray, cam: CameraModel,
                      square: bool) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return candidate poses sorted by reprojection error.

    IPPE (Collins & Bartoli 2014) gives both solutions of the planar pose
    ambiguity in closed form, which we need for tracking. A short LM refine
    polishes each one.
    """
    flag = cv2.SOLVEPNP_IPPE_SQUARE if square else cv2.SOLVEPNP_IPPE
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        obj_pts.astype(np.float64), img_pts.astype(np.float64).reshape(-1, 1, 2),
        cam.K, cam.dist, flags=flag)
    if not ok:
        return []
    out = []
    for r, t, e in zip(rvecs, tvecs, np.asarray(errs).ravel()):
        r, t = cv2.solvePnPRefineLM(obj_pts, img_pts.reshape(-1, 1, 2).astype(np.float64),
                                     cam.K, cam.dist, r.copy(), t.copy())
        proj, _ = cv2.projectPoints(obj_pts, r, t, cam.K, cam.dist)
        e = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))
        if t.ravel()[2] > 0:  # must be in front of the camera
            out.append((r.ravel(), t.ravel(), e))
    return sorted(out, key=lambda x: x[2])


class PoseEstimator:
    """Detect ArUco markers in a frame and estimate each marker's pose."""

    def __init__(self, cam: CameraModel, dictionary: str = "DICT_5X5_100",
                 marker_length_m=0.10, ambiguity_ratio: float = 1.6):
        """``marker_length_m`` is a float or a callable ``key -> length``."""
        self.cam = cam
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(get_dictionary(dictionary), params)
        self.length = marker_length_m if callable(marker_length_m) else (lambda _k: marker_length_m)
        self.ambiguity_ratio = ambiguity_ratio

    def detect(self, frame: np.ndarray) -> list[MarkerPose]:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        poses = []
        if ids is None:
            return poses
        for c, i in zip(corners, ids.ravel()):
            key = str(int(i))
            L = self.length(key)
            img = c.reshape(4, 2)
            cands = solve_planar_pose(square_object_points(L), img, self.cam, square=True)
            if not cands:
                continue
            r, t, e = cands[0]
            amb = len(cands) > 1 and cands[1][2] < self.ambiguity_ratio * max(e, 0.05)
            poses.append(MarkerPose(key, img, r, t, (L, L), e, amb, cands[1:]))
        return poses


# ---- temporal tracking -----------------------------------------------------

def rvec_to_quat(rvec: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        return np.array([1.0, 0, 0, 0])
    axis = rvec / angle
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def quat_to_rvec(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    angle = 2 * np.arccos(np.clip(q[0], -1, 1))
    s = np.sqrt(max(1 - q[0] ** 2, 0))
    if s < 1e-9:
        return np.zeros(3)
    return q[1:] / s * angle


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    R1, _ = cv2.Rodrigues(np.asarray(r1, np.float64))
    R2, _ = cv2.Rodrigues(np.asarray(r2, np.float64))
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


class PoseTracker:
    """Smooths poses over time, resolves IPPE flips, and bridges short dropouts.

    * Ambiguity: when both IPPE solutions fit about equally well (small or
      far markers seen head-on), pick the one closest to last frame's pose
      instead of letting the overlay flip back and forth.
    * Smoothing: exponential moving average on translation and on the
      rotation quaternion. ``alpha`` = weight of the new measurement.
    * Hold: keep showing a marker for ``hold_frames`` after it was lost
      (motion blur, a visitor walking past) so the overlay does not flicker.
    """

    def __init__(self, alpha: float = 0.5, hold_frames: int = 5, jump_deg: float = 35.0):
        self.alpha = alpha
        self.hold_frames = hold_frames
        self.jump_deg = jump_deg
        self.state: dict[str, tuple[MarkerPose, int]] = {}

    def update(self, detections: list[MarkerPose]) -> list[MarkerPose]:
        out, seen = [], set()
        for p in detections:
            seen.add(p.key)
            prev = self.state.get(p.key, (None, 0))[0]
            if prev is not None:
                p = self._resolve(p, prev)
                if rotation_angle_deg(p.rvec, prev.rvec) < self.jump_deg:
                    p = self._blend(p, prev)
            self.state[p.key] = (p, 0)
            out.append(p)
        for key, (p, missing) in list(self.state.items()):
            if key in seen:
                continue
            if missing + 1 > self.hold_frames:
                del self.state[key]
                continue
            held = MarkerPose(p.key, p.corners, p.rvec, p.tvec, p.size_m, p.reproj_err,
                              p.ambiguous, [], predicted=True)
            self.state[key] = (held, missing + 1)
            out.append(held)
        return out

    def _resolve(self, p: MarkerPose, prev: MarkerPose) -> MarkerPose:
        if not (p.ambiguous and p.alternatives):
            return p
        r2, t2, e2 = p.alternatives[0]
        if rotation_angle_deg(r2, prev.rvec) < rotation_angle_deg(p.rvec, prev.rvec):
            return MarkerPose(p.key, p.corners, r2, t2, p.size_m, e2, True,
                              [(p.rvec, p.tvec, p.reproj_err)])
        return p

    def _blend(self, p: MarkerPose, prev: MarkerPose) -> MarkerPose:
        a = self.alpha
        q1, q0 = rvec_to_quat(p.rvec), rvec_to_quat(prev.rvec)
        if q1 @ q0 < 0:
            q1 = -q1
        q = (1 - a) * q0 + a * q1
        t = (1 - a) * prev.tvec + a * p.tvec
        return MarkerPose(p.key, p.corners, quat_to_rvec(q), t, p.size_m, p.reproj_err,
                          p.ambiguous, p.alternatives)


def resolve_coplanar(poses: list[MarkerPose], agree_deg: float = 15.0) -> list[MarkerPose]:
    """Fix IPPE flips when several markers are known to share one plane.

    Small markers (about 20-30 px) are often flipped on real photos: both
    IPPE solutions reproject almost equally well. If the markers hang on the
    same wall / sit on the same table, their normals must agree, so we pick
    the normal that most markers can explain and, for every marker, keep the
    candidate solution closest to it. Single-frame alternative to the
    temporal choice made by :class:`PoseTracker`.
    """
    if len(poses) < 3:
        return poses
    cands = []
    for p in poses:
        sols = [(p.rvec, p.tvec, p.reproj_err)] + list(p.alternatives)
        cands.append([(cv2.Rodrigues(np.asarray(r, np.float64))[0][:, 2], r, t, e) for r, t, e in sols])
    cos_t = np.cos(np.deg2rad(agree_deg))
    best_n, best_votes = None, -1
    for sols in cands:
        for n, *_ in sols:
            votes = sum(any(n @ m >= cos_t for m, *_ in other) for other in cands)
            if votes > best_votes:
                best_n, best_votes = n, votes
    out = []
    for p, sols in zip(poses, cands):
        n, r, t, e = max(sols, key=lambda s: s[0] @ best_n)
        if n @ best_n < cos_t or r is p.rvec:
            out.append(p)
            continue
        rest = [(rr, tt, ee) for _, rr, tt, ee in sols if rr is not r]
        out.append(MarkerPose(p.key, p.corners, np.asarray(r), np.asarray(t), p.size_m, e, p.ambiguous, rest))
    return out
