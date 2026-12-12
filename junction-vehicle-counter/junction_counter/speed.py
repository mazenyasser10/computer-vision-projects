"""Stretch goal: rough speed from track displacement on a calibrated ground plane.

Calibration = 4 (or more) image points whose positions on the road are known in metres, e.g. the
corners of a lane marking or a pedestrian crossing measured with a tape or read off a map. A
homography maps image pixels to road metres; speed is the ground distance covered by the
vehicle's bottom-centre point (where it touches the road) over time.

The result is rough: the bottom of a MOG2 blob jitters, a vehicle's shadow can stretch it, and
tall vehicles lean in perspective. Expect +/-15-20% at best.
"""
from __future__ import annotations

import cv2
import numpy as np


class GroundPlane:
    def __init__(self, image_pts: list[list[float]], world_pts_m: list[list[float]]) -> None:
        src = np.asarray(image_pts, np.float32)
        dst = np.asarray(world_pts_m, np.float32)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("need >= 4 matching image/world points")
        self.H, _ = cv2.findHomography(src, dst)

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def speed_kmh(self, samples: list[tuple[int, float, float]], fps: float,
                  window: int = 10) -> float | None:
        """Speed over the last ``window`` steps of (frame, x, y) image samples (least-squares fit)."""
        if len(samples) < 3:
            return None
        s = samples[-(window + 1):]
        frames = np.array([f for f, _, _ in s], np.float64)
        w = self.to_world(np.array([[x, y] for _, x, y in s]))
        # Fit a line to position vs time: robust to per-frame jitter of the blob's bottom edge.
        dt = (frames - frames[0]) / fps
        if dt[-1] <= 0:
            return None
        vx = np.polyfit(dt, w[:, 0], 1)[0]
        vy = np.polyfit(dt, w[:, 1], 1)[0]
        return float(np.hypot(vx, vy) * 3.6)
