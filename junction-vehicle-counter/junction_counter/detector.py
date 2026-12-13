"""Moving-vehicle detection with a MOG2 background model and morphological cleanup."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    history: int = 500            # frames MOG2 remembers
    var_threshold: float = 32.0   # Mahalanobis^2 threshold; higher = less sensitive
    detect_shadows: bool = True   # shadows are marked 127 and then thrown away
    learning_rate: float = -1.0   # -1 lets OpenCV pick 1/history
    blur_ksize: int = 5           # Gaussian blur before MOG2, removes sensor noise
    open_ksize: int = 3           # opening removes speckle
    close_ksize: int = 15         # closing fills holes inside a vehicle (windscreens)
    dilate_iter: int = 2          # joins the pieces of one vehicle
    min_area: int = 400           # px^2, smaller blobs are noise / pedestrians
    max_area_frac: float = 0.4    # blobs bigger than this share of the frame = lighting change
    min_aspect: float = 0.2       # w/h limits, rejects thin slivers
    max_aspect: float = 5.0
    warmup_frames: int = 30       # detections ignored while the background is being learned
    normalize_gain: bool = True   # scale each frame to a fixed median brightness (auto-exposure)
    reset_fg_frac: float = 0.6    # foreground+shadow above this share of the frame = scene change
    reset_warmup: int = 8         # frames to re-learn the background after a scene change


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    area: float  # contour area in px^2 (not the box area)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def centroid(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


@dataclass
class VehicleDetector:
    cfg: DetectorConfig = field(default_factory=DetectorConfig)
    roi_mask: np.ndarray | None = None  # uint8, 255 = area where vehicles are looked for

    def __post_init__(self) -> None:
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.history,
            varThreshold=self.cfg.var_threshold,
            detectShadows=self.cfg.detect_shadows,
        )
        self.frame_idx = 0
        self._skip_until = self.cfg.warmup_frames
        self.scene_reset = False   # True on the frame a scene change was detected
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.open_ksize,) * 2)
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.close_ksize,) * 2)
        self.last_mask: np.ndarray | None = None

    def foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        """MOG2 -> drop shadows -> open -> close -> dilate. Returns a binary 0/255 mask."""
        k = self.cfg.blur_ksize
        img = cv2.GaussianBlur(frame, (k, k), 0) if k > 1 else frame
        if self.cfg.normalize_gain:
            # Cameras re-expose when a big bright/dark vehicle enters or a cloud passes. Vehicles
            # cover a small part of the frame, so the median is the road: pin it to 128.
            small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            med = float(np.median(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))
            if med > 1:
                img = cv2.convertScaleAbs(img, alpha=128.0 / med)
        raw = self.bg.apply(img, learningRate=self.cfg.learning_rate)
        self.scene_reset = False
        if self.frame_idx >= self._skip_until and \
                np.count_nonzero(raw) > self.cfg.reset_fg_frac * raw.size:
            # Auto-exposure jump, camera bump or cut in the footage: most of the frame changed
            # at once. Start a fresh background model instead of reporting one giant blob.
            self.bg = cv2.createBackgroundSubtractorMOG2(
                history=self.cfg.history, varThreshold=self.cfg.var_threshold,
                detectShadows=self.cfg.detect_shadows)
            self.bg.apply(img, learningRate=1.0)
            self._skip_until = self.frame_idx + self.cfg.reset_warmup
            self.scene_reset = True
            raw = np.zeros_like(raw)
        # MOG2 writes 255 for foreground and 127 for shadow: keep only the 255s.
        _, mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)
        if self.cfg.dilate_iter:
            mask = cv2.dilate(mask, self._k_open, iterations=self.cfg.dilate_iter)
        if self.roi_mask is not None:
            mask = cv2.bitwise_and(mask, self.roi_mask)
        return mask

    def detect(self, frame: np.ndarray) -> list[Detection]:
        mask = self.foreground_mask(frame)
        self.last_mask = mask
        self.frame_idx += 1
        if self.frame_idx <= self._skip_until:
            return []
        h, w = mask.shape[:2]
        max_area = self.cfg.max_area_frac * h * w
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.cfg.min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = bw / max(bh, 1)
            if not (self.cfg.min_aspect <= aspect <= self.cfg.max_aspect):
                continue
            dets.append(Detection(x, y, bw, bh, area))
        return dets
