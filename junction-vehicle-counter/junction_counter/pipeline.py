"""End-to-end: video -> MOG2 detections -> tracks -> line crossings -> per-class tallies."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from .counter import CountingLine, CrossingEvent, LineCounter
from .detector import DetectorConfig, VehicleDetector
from .speed import GroundPlane
from .tracker import CentroidTracker, Track, TrackerConfig

COLORS = {"car": (60, 200, 60), "bus": (0, 140, 255), "truck": (220, 60, 60),
          "motorcycle": (200, 60, 220), None: (200, 200, 200)}


@dataclass
class SceneConfig:
    lines: list[CountingLine]
    roi: list[list[int]] | None = None            # polygon, image px
    homography: dict | None = None                # {"image_pts": [...], "world_pts_m": [...]}
    detector: dict = field(default_factory=dict)  # overrides for DetectorConfig
    tracker: dict = field(default_factory=dict)   # overrides for TrackerConfig
    size_classifier: dict = field(default_factory=dict)
    scale: float = 1.0                            # resize frames before processing

    @classmethod
    def load(cls, path: str | Path) -> "SceneConfig":
        raw = json.loads(Path(path).read_text())
        lines = [CountingLine(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in raw.pop("lines")]
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        return cls(lines=lines, **raw)


def iter_frames(path: str | Path, scale: float = 1.0) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield frame
    finally:
        cap.release()


def video_fps(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return fps


class JunctionCounter:
    def __init__(self, scene: SceneConfig, classifier, fps: float) -> None:
        self.scene = scene
        self.fps = fps
        self.detector = VehicleDetector(DetectorConfig(**scene.detector))
        self.tracker = CentroidTracker(TrackerConfig(**scene.tracker))
        self.counter = LineCounter(scene.lines)
        self.classifier = classifier
        hg = scene.homography
        self.ground = GroundPlane(hg["image_pts"], hg["world_pts_m"]) if hg else None
        self.frame_idx = -1
        self._roi_ready = False
        self.clear_crops = True  # `harvest` keeps them

    def _init_roi(self, frame: np.ndarray) -> None:
        if self.scene.roi:
            m = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.asarray(self.scene.roi, np.int32)], 255)
            self.detector.roi_mask = m
        self._roi_ready = True

    def _classify(self, t: Track) -> None:
        crops = [c for _, c in t.crops] or [np.zeros((8, 8, 3), np.uint8)]
        p = self.classifier.predict(crops, areas=t.areas)
        t.label, t.label_conf = p.label, p.confidence

    def process(self, frame: np.ndarray) -> list[Track]:
        if not self._roi_ready:
            self._init_roi(frame)
        self.frame_idx += 1
        dets = self.detector.detect(frame)
        n_done = len(self.tracker.finished)
        if self.detector.scene_reset:
            self.tracker.flush()  # tracks can't survive a background reset
        active = self.tracker.update(dets, self.frame_idx, frame)
        for t in active:
            if len(t.centroids) < 2:
                continue
            prev, cur = t.centroids[-2][1:], t.centroids[-1][1:]
            for ln, d in self.counter.check(t.track_id, prev, cur):
                self._classify(t)
                speed = None
                if self.ground is not None:
                    speed = self.ground.speed_kmh(t.bottoms, self.fps)
                self.counter.record(CrossingEvent(
                    self.frame_idx, self.frame_idx / self.fps, t.track_id, ln.name, d,
                    t.label, t.label_conf, None if speed is None else round(speed, 1)))
                t.counted = True
        # Tracks that just ended: re-classify with all their crops (usually more accurate,
        # because the vehicle is often biggest after it has crossed the line).
        for t in self.tracker.finished[n_done:]:
            self._finalize(t)
        return active

    def _finalize(self, t: Track) -> None:
        if t.counted:
            self._classify(t)
            self.counter.relabel(t.track_id, t.label, t.label_conf)
        if self.clear_crops:
            t.crops.clear()  # free memory

    def finish(self) -> dict:
        n = len(self.tracker.finished)
        self.tracker.flush()
        for t in self.tracker.finished[n:]:
            self._finalize(t)
        return self.counter.summary()

    # ---------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, active: Iterable[Track]) -> np.ndarray:
        out = frame.copy()
        for ln in self.scene.lines:
            p1 = tuple(int(v) for v in ln.p1)
            p2 = tuple(int(v) for v in ln.p2)
            cv2.line(out, p1, p2, (0, 255, 255), 2)
            cv2.putText(out, ln.name, (p1[0] + 4, p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
        if self.scene.roi:
            cv2.polylines(out, [np.asarray(self.scene.roi, np.int32)], True, (255, 255, 0), 1)
        for t in active:
            x, y, w, h = t.bbox
            col = COLORS.get(t.label, COLORS[None])
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
            tag = f"#{t.track_id}" + (f" {t.label} {t.label_conf:.2f}" if t.label else "")
            cv2.putText(out, tag, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                        cv2.LINE_AA)
            pts = np.array([[cx, cy] for _, cx, cy in t.centroids[-30:]], np.int32)
            cv2.polylines(out, [pts], False, col, 1)
        # tally panel
        tot = self.counter.totals_by_class()
        lines = [f"total {sum(tot.values())}"] + [f"{k}: {v}" for k, v in tot.items()]
        cv2.rectangle(out, (0, 0), (150, 18 * len(lines) + 8), (0, 0, 0), -1)
        for i, s in enumerate(lines):
            cv2.putText(out, s, (6, 18 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        COLORS.get(s.split(":")[0], (255, 255, 255)), 1, cv2.LINE_AA)
        return out


def run_video(video: str | Path, scene: SceneConfig, classifier, out_dir: str | Path | None,
              write_video: bool = True, max_frames: int | None = None,
              snapshot_frames: Iterable[int] = ()) -> dict:
    fps = video_fps(video)
    jc = JunctionCounter(scene, classifier, fps)
    writer = None
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    snaps = set(snapshot_frames)
    for i, frame in enumerate(iter_frames(video, scene.scale)):
        if max_frames is not None and i >= max_frames:
            break
        active = jc.process(frame)
        if out_dir and (write_video or i in snaps):
            vis = jc.draw(frame, active)
            if write_video:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(vis)
            if i in snaps:
                cv2.imwrite(str(out_dir / f"frame_{i:05d}.jpg"), vis)
                cv2.imwrite(str(out_dir / f"mask_{i:05d}.png"), jc.detector.last_mask)
    if writer is not None:
        writer.release()
    summary = jc.finish()
    summary["frames"] = jc.frame_idx + 1
    summary["fps"] = fps
    if out_dir:
        with open(out_dir / "events.csv", "w", newline="") as f:
            fields = list(CrossingEvent.__dataclass_fields__)
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for ev in jc.counter.events:
                wr.writerow(asdict(ev))
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    summary["_events"] = jc.counter.events
    return summary
