"""Simple multi-object tracker: greedy IoU / centroid-distance association.

Background subtraction gives one blob per vehicle most of the time, so a lightweight tracker is
enough. Each track keeps its centroid history (for line crossing and speed) and a few of its
largest crops (for the CNN classifier).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Detection


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    first_frame: int
    last_frame: int
    centroids: list[tuple[int, float, float]] = field(default_factory=list)  # (frame, cx, cy)
    bottoms: list[tuple[int, float, float]] = field(default_factory=list)    # (frame, cx, ybottom)
    areas: list[float] = field(default_factory=list)
    crops: list[tuple[float, np.ndarray]] = field(default_factory=list)      # (area, BGR crop)
    hits: int = 1
    missed: int = 0
    counted: bool = False
    label: str | None = None
    label_conf: float = 0.0

    @property
    def centroid(self) -> tuple[float, float]:
        return self.centroids[-1][1], self.centroids[-1][2]

    def predicted_bbox(self) -> tuple[int, int, int, int]:
        """Constant-velocity guess of where the box is now (helps after a missed frame)."""
        if len(self.centroids) < 2:
            return self.bbox
        (f0, x0, y0), (f1, x1, y1) = self.centroids[-2], self.centroids[-1]
        dt = max(f1 - f0, 1)
        steps = self.missed + 1
        dx, dy = (x1 - x0) / dt * steps, (y1 - y0) / dt * steps
        x, y, w, h = self.bbox
        return int(x + dx), int(y + dy), w, h


@dataclass
class TrackerConfig:
    iou_threshold: float = 0.15     # min IoU to accept a match
    max_distance: float = 80.0      # px; fallback match by centroid distance
    max_missed: int = 8             # frames a track survives without a detection
    min_hits: int = 3               # frames before a track is trusted (counted)
    crops_per_track: int = 5        # largest crops kept for classification


class CentroidTracker:
    def __init__(self, cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        self.tracks: dict[int, Track] = {}
        self.finished: list[Track] = []
        self._next_id = 1

    def update(self, dets: list[Detection], frame_idx: int,
               frame: np.ndarray | None = None) -> list[Track]:
        tracks = list(self.tracks.values())
        pairs: list[tuple[float, int, int]] = []
        for ti, t in enumerate(tracks):
            pb = t.predicted_bbox()
            pcx, pcy = pb[0] + pb[2] / 2, pb[1] + pb[3] / 2
            for di, d in enumerate(dets):
                ov = iou(pb, d.bbox)
                dist = float(np.hypot(d.centroid[0] - pcx, d.centroid[1] - pcy))
                if ov >= self.cfg.iou_threshold:
                    pairs.append((1.0 + ov, ti, di))          # IoU matches rank first
                elif dist <= self.cfg.max_distance:
                    pairs.append((1.0 - dist / self.cfg.max_distance, ti, di))
        pairs.sort(reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._assign(tracks[ti], dets[di], frame_idx, frame)

        for ti, t in enumerate(tracks):
            if ti not in used_t:
                t.missed += 1
                if t.missed > self.cfg.max_missed:
                    self.finished.append(self.tracks.pop(t.track_id))
        for di, d in enumerate(dets):
            if di not in used_d:
                t = Track(self._next_id, d.bbox, frame_idx, frame_idx)
                self._next_id += 1
                t.hits = 0
                self._assign(t, d, frame_idx, frame)
                self.tracks[t.track_id] = t
        return [t for t in self.tracks.values() if t.missed == 0 and t.hits >= self.cfg.min_hits]

    def _assign(self, t: Track, d: Detection, frame_idx: int, frame: np.ndarray | None) -> None:
        t.bbox = d.bbox
        t.last_frame = frame_idx
        t.hits += 1
        t.missed = 0
        cx, cy = d.centroid
        t.centroids.append((frame_idx, cx, cy))
        t.bottoms.append((frame_idx, cx, float(d.y + d.h)))
        t.areas.append(d.area)
        if frame is not None:
            self._keep_crop(t, d, frame)

    def _keep_crop(self, t: Track, d: Detection, frame: np.ndarray) -> None:
        k = self.cfg.crops_per_track
        if len(t.crops) >= k and d.area <= t.crops[-1][0]:
            return
        x, y, w, h = d.bbox
        pad = int(0.1 * max(w, h))
        H, W = frame.shape[:2]
        crop = frame[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)].copy()
        t.crops.append((d.area, crop))
        t.crops.sort(key=lambda c: -c[0])
        del t.crops[k:]

    def flush(self) -> None:
        self.finished.extend(self.tracks.values())
        self.tracks.clear()
