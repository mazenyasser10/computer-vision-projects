"""Per-bay occupancy scoring and classification.

Cues (all classical, all per bay, all "fraction of the bay's pixels that ..."):

* **edges** - Canny edge density. A car (body outline, windows, wheels, shadow boundary)
  produces many more edges than flat asphalt. Stateless, so a car parked all day is still seen.
  When a photo of the empty lot is supplied, edges that already exist there (painted lines,
  kerbs, drains) are masked out, so only *new* edges count.
* **mog2** - background modelling with OpenCV's MOG2: fraction of foreground pixels. Plain MOG2
  slowly absorbs a parked car into the background, so this module uses *selective updating*:
  bays that the edge cue says hold a car are replaced by the model's own background image
  before each update, so only empty bays (lighting drift) are learned. Gating on the edge cue,
  not on MOG2's own output, stops a stale background from locking a bay "occupied" forever.
  Best for real video (many frames per minute).
* **refdiff** - difference from a photo of the empty lot (gain-normalised, CLAHE, blurred).
  A static background model; needs ``set_reference``. Best for time-lapse snapshots (minutes
  apart), where MOG2 has too few frames to learn from.

``method="hybrid"`` averages the normalised edge score with refdiff (if a reference was set)
or MOG2 (if not). Every frame is gain-normalised on the median brightness of the area outside
the bays, so slow day/dusk lighting changes are not mistaken for cars.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .bays import Bay, bay_masks

METHODS = ("edges", "mog2", "refdiff", "hybrid")


@dataclass
class DetectorConfig:
    method: str = "hybrid"
    # Thresholds: fraction of bay pixels. edge/refdiff were fitted on the PKLot UFPR04 dev days;
    # fg (MOG2) on the synthetic video, because PKLot snapshots are too sparse for MOG2.
    # They are starting points: re-fit them for a new camera with `python -m parking_counter fit`.
    edge_threshold: float = 0.03
    fg_threshold: float = 0.30
    refdiff_threshold: float = 0.55
    # Edge cue
    canny_low: int = 50
    canny_high: int = 150
    use_clahe: bool = True  # local contrast normalisation, helps under shade / dusk
    ref_edge_dilate: int = 7  # px; how far from an existing (empty-lot) edge a new edge must be
    # MOG2 cue
    mog2_history: int = 500
    mog2_var_threshold: float = 25.0
    learning_rate: float = 0.005  # after warm-up; -1 lets OpenCV pick 1/history
    warmup_frames: int = 30  # frames fed with full learning at start (ideally an empty lot)
    # Reference-difference cue
    refdiff_pixel_delta: int = 30  # grey levels a pixel must differ from the empty lot by
    gain_normalise: bool = True
    # Geometry
    roi_shrink: float = 0.15  # shrink bay polygons toward their centre to skip painted lines


class OccupancyDetector:
    def __init__(self, bays: list[Bay], frame_shape: tuple[int, ...], config: DetectorConfig | None = None):
        self.cfg = config or DetectorConfig()
        if self.cfg.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.bays = bays
        self.masks = bay_masks(bays, frame_shape, shrink=self.cfg.roi_shrink)
        self.areas = np.array([max(int(m.sum()), 1) for m in self.masks], dtype=np.float64)
        # Flat index arrays are much faster than boolean masks for per-bay sums.
        self._idx = [np.flatnonzero(m) for m in self.masks]
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._mog = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.mog2_history, varThreshold=self.cfg.mog2_var_threshold, detectShadows=True
        )
        self._frames_seen = 0
        outside = ~np.logical_or.reduce(bay_masks(bays, frame_shape, shrink=-0.1)) if bays else None
        self._outside_idx = np.flatnonzero(outside) if outside is not None and outside.any() else None
        self._ref_level: float | None = None
        self._ref_gray: np.ndarray | None = None
        self._ref_edges: np.ndarray | None = None
        n = len(bays)
        self.last_edges: np.ndarray | None = None
        self.last_fg: np.ndarray | None = None
        self.last_raw = {"edges": np.zeros(n), "mog2": np.zeros(n), "refdiff": np.zeros(n)}

    @property
    def has_reference(self) -> bool:
        return self._ref_gray is not None

    # ---- preprocessing --------------------------------------------------------------------
    def _level(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        src = gray.ravel()[self._outside_idx] if self._outside_idx is not None else gray.ravel()
        return float(np.median(src)) + 1e-6

    def _normalise(self, frame: np.ndarray) -> np.ndarray:
        """Scale the frame so the median brightness outside the bays matches the reference level."""
        if not self.cfg.gain_normalise:
            return frame
        level = self._level(frame)
        if self._ref_level is None:
            self._ref_level = level
        return cv2.convertScaleAbs(frame, alpha=self._ref_level / level)

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.cfg.use_clahe:
            gray = self._clahe.apply(gray)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _per_bay(self, binary: np.ndarray) -> np.ndarray:
        flat = binary.ravel()
        return np.array([np.count_nonzero(flat[i]) for i in self._idx]) / self.areas

    # ---- reference / warm-up --------------------------------------------------------------
    def set_reference(self, empty_frame: np.ndarray, warmup_mog2: bool = True) -> None:
        """Give the detector a photo of the empty lot (same camera, same size)."""
        self._ref_level = self._level(empty_frame)
        ref = self._normalise(empty_frame)
        self._ref_gray = self._gray(ref)
        e = cv2.Canny(self._ref_gray, self.cfg.canny_low, self.cfg.canny_high)
        k = max(1, self.cfg.ref_edge_dilate)
        self._ref_edges = cv2.dilate(e, np.ones((k, k), np.uint8)) > 0
        if warmup_mog2:
            for _ in range(self.cfg.warmup_frames):
                self.warmup(empty_frame)

    def warmup(self, frame: np.ndarray) -> None:
        """Feed a frame (ideally of the empty lot) to the background model with full learning."""
        self._mog.apply(self._normalise(frame), learningRate=-1)
        self._frames_seen += 1

    # ---- cues -----------------------------------------------------------------------------
    def edge_scores(self, frame: np.ndarray, gray: np.ndarray | None = None) -> np.ndarray:
        g = self._gray(frame) if gray is None else gray
        edges = cv2.Canny(g, self.cfg.canny_low, self.cfg.canny_high) > 0
        if self._ref_edges is not None:
            edges &= ~self._ref_edges
        self.last_edges = edges
        self.last_raw["edges"] = self._per_bay(edges)
        return self.last_raw["edges"]

    def refdiff_scores(self, gray: np.ndarray) -> np.ndarray:
        if self._ref_gray is None:
            raise RuntimeError("refdiff needs an empty-lot reference: call set_reference() first")
        diff = cv2.absdiff(gray, self._ref_gray) > self.cfg.refdiff_pixel_delta
        self.last_raw["refdiff"] = self._per_bay(diff)
        return self.last_raw["refdiff"]

    def mog2_scores(self, frame_n: np.ndarray, gate: np.ndarray) -> np.ndarray:
        if self._frames_seen < self.cfg.warmup_frames:
            fg = self._mog.apply(frame_n, learningRate=-1)
        else:
            fg = self._mog.apply(frame_n, learningRate=0)  # classify without learning
            upd = frame_n
            if gate.any():
                bg = self._mog.getBackgroundImage()
                upd = frame_n.copy()
                frozen = np.zeros(frame_n.shape[:2], bool)
                for k in np.flatnonzero(gate):
                    frozen |= self.masks[k]
                upd[frozen] = bg[frozen]
            self._mog.apply(upd, learningRate=self.cfg.learning_rate)
        self._frames_seen += 1
        self.last_fg = fg
        self.last_raw["mog2"] = self._per_bay(fg == 255)  # 127 = shadow, treated as background
        return self.last_raw["mog2"]

    # ---- main entry -----------------------------------------------------------------------
    def process(self, frame: np.ndarray, gate: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (score, raw_occupied) per bay. ``score`` is normalised so 1.0 = on the threshold.

        ``gate`` optionally overrides which bays are frozen in MOG2's selective update (``fit``
        passes the ground truth); by default the edge cue decides.
        """
        c, m = self.cfg, self.cfg.method
        frame_n = self._normalise(frame)
        gray = self._gray(frame_n)
        e = self.edge_scores(frame_n, gray) / c.edge_threshold  # always: it also gates MOG2
        second = None
        use_ref = m == "refdiff" or (m == "hybrid" and self.has_reference)
        if use_ref:
            second = self.refdiff_scores(gray) / c.refdiff_threshold
        elif m in ("mog2", "hybrid"):
            second = self.mog2_scores(frame_n, (e >= 1.0) if gate is None else np.asarray(gate, bool)) / c.fg_threshold
        if m == "edges":
            score = e
        elif m in ("mog2", "refdiff"):
            score = second
        else:
            score = 0.5 * (e + second)
        return score, score >= 1.0


def fit_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Pick the score threshold that maximises balanced accuracy on labelled samples.

    Returns (threshold, balanced_accuracy). Works on raw or normalised scores.
    """
    scores = np.asarray(scores, float).ravel()
    labels = np.asarray(labels, bool).ravel()
    if labels.all() or (~labels).all():
        raise ValueError("Need both occupied and empty samples to fit a threshold.")
    cands = np.unique(np.quantile(scores, np.linspace(0, 1, 401)))
    best_t, best_ba = float(cands[0]), -1.0
    for t in cands:
        pred = scores >= t
        tpr = (pred & labels).sum() / labels.sum()
        tnr = (~pred & ~labels).sum() / (~labels).sum()
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba:
            best_t, best_ba = float(t), float(ba)
    return best_t, best_ba


def fit_hybrid_weight(e: np.ndarray, s: np.ndarray, labels: np.ndarray, te: float, ts: float) -> tuple[float, float]:
    """Balanced accuracy of the hybrid rule 0.5*(e/te + s/ts) >= 1 for given per-cue thresholds."""
    pred = 0.5 * (e / te + s / ts) >= 1.0
    labels = np.asarray(labels, bool)
    tpr = (pred & labels).sum() / max(labels.sum(), 1)
    tnr = (~pred & ~labels).sum() / max((~labels).sum(), 1)
    return float(0.5 * (tpr + tnr)), float((pred == labels).mean())
