"""Lane & vehicle-edge detection pipeline.

Every stage is a small, named function so a reviewer can audit it line by line:

    grayscale + blur -> Canny -> trapezoidal ROI mask -> HoughLinesP
    -> slope-based left/right separation -> per-side line fit
    -> temporal smoothing across frames
    -> lane-departure estimate (stretch goal)
    -> vehicle-edge cue inside the ego lane

No learned weights are used anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# --------------------------------------------------------------------------- config
@dataclass
class DetectorConfig:
    # Pre-processing
    blur_ksize: int = 5
    use_clahe: bool = False          # contrast boost, helps night clips
    use_color_mask: bool = False     # keep only white/yellow pixels before Canny
    canny_low: int = 50
    canny_high: int = 150
    # ROI trapezoid, as fractions of width/height: (bottom-left, top-left, top-right, bottom-right)
    roi_top_y: float = 0.60
    roi_bottom_y: float = 0.95
    roi_top_left_x: float = 0.42
    roi_top_right_x: float = 0.58
    roi_bottom_left_x: float = 0.05
    roi_bottom_right_x: float = 0.95
    # Hough
    hough_rho: float = 1.0
    hough_theta_deg: float = 1.0
    hough_threshold: int = 20
    hough_min_len: int = 15
    hough_max_gap: int = 60
    # Slope filtering (|dy/dx|): rejects near-horizontal clutter and near-vertical noise
    min_abs_slope: float = 0.4
    max_abs_slope: float = 5.0
    # Temporal smoothing
    ema_alpha: float = 0.25           # weight of the new measurement
    max_missing_frames: int = 10      # hold last estimate this many frames
    max_jump_px: float = 80.0         # reject a measurement that jumps more than this at the bottom row
    # Lane departure (stretch goal)
    lane_width_m: float = 3.5         # GUESS: typical Egyptian highway lane width
    warn_offset_m: float = 0.5        # warn when the car centre is this far from lane centre
    camera_center_x: float = 0.5      # fraction of width where the camera sits laterally
    # Vehicle-edge cue
    detect_vehicle_edges: bool = True
    vehicle_min_edge_len_frac: float = 0.25   # horizontal edge must span this fraction of lane width


# --------------------------------------------------------------------------- results
@dataclass
class LaneLine:
    """Line parameterised as x = m*y + b (stable for near-vertical lane lines)."""
    m: float
    b: float

    def x_at(self, y: float) -> float:
        return self.m * y + self.b

    def as_array(self) -> np.ndarray:
        return np.array([self.m, self.b], dtype=np.float64)

    @staticmethod
    def from_array(a: np.ndarray) -> "LaneLine":
        return LaneLine(float(a[0]), float(a[1]))


@dataclass
class FrameResult:
    left: Optional[LaneLine]
    right: Optional[LaneLine]
    left_measured: bool
    right_measured: bool
    offset_m: Optional[float]        # +ve: car is right of lane centre
    departure_warning: bool
    vehicle_box: Optional[tuple]     # (x1, y1, x2, y2) of the vehicle-edge cue, or None
    debug: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- stages
def preprocess(frame: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    """Grayscale (+ optional CLAHE / colour mask) + Gaussian blur."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg.use_clahe:
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    if cfg.use_color_mask:
        gray = cv2.bitwise_and(gray, gray, mask=white_yellow_mask(frame))
    k = cfg.blur_ksize | 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def white_yellow_mask(frame: np.ndarray) -> np.ndarray:
    """HLS threshold for white and yellow paint. Optional; not in the base pipeline.

    The white threshold is adaptive: paint is the brightest few percent of the
    road surface, so we threshold lightness at the 93rd percentile of the lower
    half of the frame (never below 60). A fixed L>170 works in daylight but
    deletes all paint at night."""
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    L = hls[..., 1]
    thr = max(60, int(np.percentile(L[L.shape[0] // 2:], 93)))
    white = cv2.inRange(hls, (0, thr, 0), (180, 255, 255))
    yellow = cv2.inRange(hls, (15, 80, 90), (35, 220, 255))
    mask = cv2.bitwise_or(white, yellow)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def edges(gray: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    return cv2.Canny(gray, cfg.canny_low, cfg.canny_high)


def roi_polygon(shape: tuple, cfg: DetectorConfig) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[
        (cfg.roi_bottom_left_x * w, cfg.roi_bottom_y * h),
        (cfg.roi_top_left_x * w, cfg.roi_top_y * h),
        (cfg.roi_top_right_x * w, cfg.roi_top_y * h),
        (cfg.roi_bottom_right_x * w, cfg.roi_bottom_y * h),
    ]], dtype=np.int32)


def apply_roi(img: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, roi_polygon(img.shape, cfg), 255)
    return cv2.bitwise_and(img, mask)


def hough_segments(edge_img: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    lines = cv2.HoughLinesP(edge_img, cfg.hough_rho, np.deg2rad(cfg.hough_theta_deg),
                            cfg.hough_threshold, minLineLength=cfg.hough_min_len,
                            maxLineGap=cfg.hough_max_gap)
    return np.zeros((0, 4), np.int32) if lines is None else lines.reshape(-1, 4)


def split_left_right(segments: np.ndarray, width: int, cfg: DetectorConfig):
    """Slope-based separation. In image coordinates y grows downwards, so the
    left lane line has negative slope and the right one positive slope. We also
    require each segment to lie on its own half of the image."""
    left, right = [], []
    mid = width * cfg.camera_center_x
    for x1, y1, x2, y2 in segments:
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not (cfg.min_abs_slope <= abs(slope) <= cfg.max_abs_slope):
            continue
        if slope < 0 and max(x1, x2) < mid:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and min(x1, x2) > mid:
            right.append((x1, y1, x2, y2))
    return np.array(left, np.float64).reshape(-1, 4), np.array(right, np.float64).reshape(-1, 4)


def fit_side(segs: np.ndarray) -> Optional[LaneLine]:
    """Length-weighted least-squares fit of x = m*y + b over segment endpoints."""
    if len(segs) == 0:
        return None
    ys = np.concatenate([segs[:, 1], segs[:, 3]])
    xs = np.concatenate([segs[:, 0], segs[:, 2]])
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    wts = np.concatenate([lengths, lengths])
    if np.ptp(ys) < 1:
        return None
    m, b = np.polyfit(ys, xs, 1, w=np.sqrt(wts))
    return LaneLine(float(m), float(b))


# --------------------------------------------------------------------------- smoothing
class _SideTracker:
    """Exponential moving average with outlier rejection and hold-over."""

    def __init__(self, cfg: DetectorConfig, y_ref: float):
        self.cfg, self.y_ref = cfg, y_ref
        self.state: Optional[np.ndarray] = None
        self.missing = 0

    def update(self, meas: Optional[LaneLine]) -> tuple[Optional[LaneLine], bool]:
        accepted = False
        if meas is not None:
            if self.state is None:
                self.state, accepted = meas.as_array(), True
            else:
                prev = LaneLine.from_array(self.state)
                if abs(meas.x_at(self.y_ref) - prev.x_at(self.y_ref)) <= self.cfg.max_jump_px:
                    a = self.cfg.ema_alpha
                    self.state = (1 - a) * self.state + a * meas.as_array()
                    accepted = True
        if accepted:
            self.missing = 0
        else:
            self.missing += 1
            if self.missing > self.cfg.max_missing_frames:
                self.state = None
        return (None if self.state is None else LaneLine.from_array(self.state)), accepted


# --------------------------------------------------------------------------- detector
class LaneDetector:
    def __init__(self, cfg: Optional[DetectorConfig] = None):
        self.cfg = cfg or DetectorConfig()
        self._left: Optional[_SideTracker] = None
        self._right: Optional[_SideTracker] = None

    def reset(self) -> None:
        self._left = self._right = None

    def process(self, frame: np.ndarray) -> FrameResult:
        cfg = self.cfg
        h, w = frame.shape[:2]
        y_bot, y_top = cfg.roi_bottom_y * h, cfg.roi_top_y * h
        if self._left is None:
            self._left, self._right = _SideTracker(cfg, y_bot), _SideTracker(cfg, y_bot)

        gray = preprocess(frame, cfg)
        edge_img = edges(gray, cfg)
        roi_edges = apply_roi(edge_img, cfg)
        segs = hough_segments(roi_edges, cfg)
        lsegs, rsegs = split_left_right(segs, w, cfg)

        left, lok = self._left.update(fit_side(lsegs))
        right, rok = self._right.update(fit_side(rsegs))

        offset_m, warn = None, False
        if left is not None and right is not None:
            xl, xr = left.x_at(y_bot), right.x_at(y_bot)
            lane_px = xr - xl
            if lane_px > 1:
                car_x = w * cfg.camera_center_x
                offset_m = (car_x - (xl + xr) / 2) * cfg.lane_width_m / lane_px
                warn = abs(offset_m) > cfg.warn_offset_m

        vbox = None
        if cfg.detect_vehicle_edges and left is not None and right is not None:
            vbox = vehicle_edge_cue(edge_img, left, right, y_top, y_bot, cfg)

        return FrameResult(left, right, lok, rok, offset_m, warn, vbox,
                           debug={"edges": edge_img, "roi_edges": roi_edges,
                                  "segments": segs, "left_segs": lsegs, "right_segs": rsegs})


def vehicle_edge_cue(edge_img: np.ndarray, left: LaneLine, right: LaneLine,
                     y_top: float, y_bot: float, cfg: DetectorConfig) -> Optional[tuple]:
    """Find the nearest strong *horizontal* edge inside the ego-lane polygon.

    Lane paint gives near-vertical edges; the bottom/bumper/shadow of a lead
    vehicle gives a long horizontal edge. Scanning rows from the bottom up, the
    first row whose horizontal-edge run covers enough of the lane width is taken
    as the lead vehicle's base. Returns a box above that row, sized by lane width.
    This is a cue, not a detector: it says "something with a horizontal edge is
    in my lane at this distance".
    """
    h, w = edge_img.shape[:2]
    # keep only horizontal edge runs: a 1x9 opening removes near-vertical paint edges
    kernel = np.ones((1, 9), np.uint8)
    horiz = cv2.morphologyEx(edge_img, cv2.MORPH_OPEN, kernel)
    # stop a bit above the ROI top so the vanishing area doesn't trigger
    y_start, y_end = int(y_bot) - 1, int(y_top) + 5
    for y in range(y_start, y_end, -1):
        xl, xr = left.x_at(y), right.x_at(y)
        lane_w = xr - xl
        if lane_w < 10:
            break
        a, b = int(max(0, xl + 0.1 * lane_w)), int(min(w, xr - 0.1 * lane_w))
        if b <= a:
            continue
        if np.count_nonzero(horiz[y, a:b]) >= cfg.vehicle_min_edge_len_frac * lane_w:
            bw = int(lane_w * 0.8)
            cx = int((xl + xr) / 2)
            return (cx - bw // 2, max(0, y - int(bw * 0.8)), cx + bw // 2, y)
    return None
