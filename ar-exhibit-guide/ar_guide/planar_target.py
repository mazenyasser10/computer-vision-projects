"""Custom printed marker (any textured picture/label) found via homography.

This is the brief's alternative to ArUco: instead of a black-and-white code,
the "marker" is the exhibit label or poster itself. Pipeline:

    ORB keypoints (reference + frame) -> Hamming kNN matching -> Lowe ratio
    test -> RANSAC homography -> project the reference rectangle -> solvePnP
    on all RANSAC inliers (in metres on the target plane).

It needs texture: plain text on a white card or a glossy, reflective label
will match poorly. ArUco is far more robust; use image targets where you
cannot stick a code next to the exhibit.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraModel
from .pose import MarkerPose, solve_planar_pose


@dataclass
class _Ref:
    name: str
    size_px: tuple[int, int]
    size_m: tuple[float, float]
    kps: np.ndarray       # (N, 2) pixel coords in the reference image
    desc: np.ndarray


class PlanarTargetDetector:
    def __init__(self, cam: CameraModel, n_features: int = 1500, ratio: float = 0.75,
                 min_inliers: int = 25, max_ref_side: int = 640):
        self.cam = cam
        self.orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, nlevels=8)
        self.ref_orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.max_ref_side = max_ref_side
        self.refs: list[_Ref] = []

    def add_target(self, name: str, image: np.ndarray, width_m: float) -> None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        s = min(1.0, self.max_ref_side / max(gray.shape))
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kps, desc = self.ref_orb.detectAndCompute(gray, None)
        if desc is None or len(kps) < self.min_inliers:
            raise ValueError(f"Target '{name}' has too little texture ({len(kps or [])} keypoints)")
        h, w = gray.shape
        height_m = width_m * h / w
        self.refs.append(_Ref(name, (w, h), (width_m, height_m),
                              np.float32([k.pt for k in kps]), desc))

    def detect(self, frame: np.ndarray) -> list[MarkerPose]:
        if not self.refs:
            return []
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kps) < self.min_inliers:
            return []
        frame_pts = np.float32([k.pt for k in kps])
        out = []
        for ref in self.refs:
            pose = self._match(ref, desc, frame_pts)
            if pose is not None:
                out.append(pose)
        return out

    def _match(self, ref: _Ref, desc: np.ndarray, frame_pts: np.ndarray) -> MarkerPose | None:
        knn = self.matcher.knnMatch(ref.desc, desc, k=2)
        good = [m for m, *rest in knn if rest and m.distance < self.ratio * rest[0].distance]
        if len(good) < self.min_inliers:
            return None
        src = ref.kps[[m.queryIdx for m in good]]
        dst = frame_pts[[m.trainIdx for m in good]]
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None or mask.sum() < self.min_inliers:
            return None
        inl = mask.ravel().astype(bool)
        w, h = ref.size_px
        rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners = cv2.perspectiveTransform(rect, H).reshape(4, 2)
        if not cv2.isContourConvex(corners.astype(np.float32)):
            return None
        # Reference pixel -> metres on the target plane (origin at centre, y up).
        wm, hm = ref.size_m
        obj = np.column_stack([(src[inl, 0] / w - 0.5) * wm, (0.5 - src[inl, 1] / h) * hm,
                               np.zeros(inl.sum())])
        cands = solve_planar_pose(obj, dst[inl], self.cam, square=False)
        if not cands:
            return None
        r, t, e = cands[0]
        return MarkerPose(ref.name, corners, r, t, (wm, hm), e, False, cands[1:])
