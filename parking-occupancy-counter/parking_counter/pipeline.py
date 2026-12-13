"""End-to-end pipeline: frames -> (undistort) -> per-bay cues -> classification -> smoothing
-> overlay / per-frame CSV / occupancy log."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .bays import load_bays, scale_bays
from .calibration import Undistorter
from .detector import DetectorConfig, OccupancyDetector
from .occupancy_log import OccupancyLogger
from .smoothing import TemporalSmoother
from .sources import iter_frames
from .viz import draw_overlay


@dataclass
class RunOptions:
    source: str
    bays_path: str
    out_dir: str = "outputs/run"
    detector: DetectorConfig | None = None
    calibration: str | None = None
    empty_reference: str | None = None
    start_time: datetime | None = None
    seconds_per_frame: float | None = None
    every: int = 1
    max_frames: int | None = None
    log_interval_s: float = 60.0
    smooth_alpha: float = 0.15
    smooth_min_hold: int = 5
    save_video: bool = True
    show: bool = False


def run(opts: RunOptions) -> dict:
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bays, drawn_size = load_bays(opts.bays_path)
    frames = iter_frames(opts.source, opts.start_time, opts.seconds_per_frame, opts.every, opts.max_frames)

    detector = smoother = logger = writer = undistort = None
    per_frame_f = (out / "per_frame.csv").open("w", newline="")
    per_frame = csv.writer(per_frame_f)
    n_done = 0
    rates = []
    try:
        for idx, ts, frame in frames:
            if detector is None:  # lazy init: need the frame size
                h, w = frame.shape[:2]
                if opts.calibration:
                    undistort = Undistorter(opts.calibration, (w, h))
                if drawn_size and tuple(drawn_size) != (w, h):
                    bays = scale_bays(bays, tuple(drawn_size), (w, h))
                detector = OccupancyDetector(bays, frame.shape, opts.detector)
                if opts.empty_reference:
                    empty = cv2.imread(opts.empty_reference)
                    if empty is None:
                        raise FileNotFoundError(opts.empty_reference)
                    empty = cv2.resize(empty, (w, h))
                    if undistort:
                        empty = undistort(empty)
                    detector.set_reference(empty)
                smoother = TemporalSmoother(len(bays), alpha=opts.smooth_alpha, min_hold=opts.smooth_min_hold)
                logger = OccupancyLogger(out / "occupancy_log.csv", [b.id for b in bays], opts.log_interval_s)
                per_frame.writerow(["frame", "timestamp"] + [b.id for b in bays])
                if opts.save_video:
                    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            if undistort:
                frame = undistort(frame)
            score, raw = detector.process(frame)
            state = smoother.update(raw)
            logger.log(ts, state)
            per_frame.writerow([idx, ts.isoformat(timespec="seconds")] + state.astype(int).tolist())
            rates.append(state.mean())
            if writer is not None or opts.show:
                vis = draw_overlay(frame, bays, state, score, ts)
                if writer is not None:
                    writer.write(vis)
                if opts.show:
                    cv2.imshow("parking occupancy", vis)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
            n_done += 1
        if logger is not None and n_done:
            logger.log(ts, state, force=True)
    finally:
        per_frame_f.close()
        if logger:
            logger.close()
        if writer:
            writer.release()
        if opts.show:
            cv2.destroyAllWindows()
    return {
        "frames": n_done,
        "bays": len(bays),
        "mean_occupancy": float(np.mean(rates)) if rates else 0.0,
        "out_dir": str(out),
    }
