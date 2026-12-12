"""Feature detection and descriptor matching with Lowe's ratio test."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    keypoints: np.ndarray  # (N, 2) float32 pixel coordinates
    descriptors: np.ndarray


def make_detector(method: str = "sift", n_features: int = 4000):
    method = method.lower()
    if method == "sift":
        return cv2.SIFT_create(nfeatures=n_features)
    if method == "orb":
        return cv2.ORB_create(nfeatures=n_features)
    raise ValueError(f"unknown detector {method!r} (use 'sift' or 'orb')")


def detect(image: np.ndarray, detector) -> Features:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    kps, desc = detector.detectAndCompute(gray, None)
    pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    if desc is None:
        desc = np.zeros((0, 128), np.float32)
    return Features(pts, desc)


def match(f1: Features, f2: Features, ratio: float = 0.75) -> np.ndarray:
    """Return (M, 2) index pairs (i in f1, j in f2) that pass the ratio test.

    For each descriptor in f1 we find its two nearest neighbours in f2 and keep
    the match only if the best is clearly better than the second best
    (d1 < ratio * d2), which rejects ambiguous matches on repetitive texture.
    """
    if len(f1.descriptors) < 2 or len(f2.descriptors) < 2:
        return np.zeros((0, 2), int)
    binary = f1.descriptors.dtype == np.uint8
    norm = cv2.NORM_HAMMING if binary else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(f1.descriptors, f2.descriptors, k=2)
    good = [(m.queryIdx, m.trainIdx) for pair in knn if len(pair) == 2
            for m, n in [pair] if m.distance < ratio * n.distance]
    return np.array(good, dtype=int).reshape(-1, 2)
