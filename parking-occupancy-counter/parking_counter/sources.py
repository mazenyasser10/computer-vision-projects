"""Frame sources: a video file, a live camera index, or a folder of time-ordered images.

Every source yields ``(index, timestamp, frame)``. Timestamps matter for the occupancy log:

* video / camera: ``start_time + index * seconds_per_frame`` (``seconds_per_frame`` defaults to
  1/fps; set it larger for time-lapse footage, e.g. one frame every 30 s).
* image folder: parsed from file names like PKLot's ``2012-09-11_15_16_58.jpg`` when possible,
  otherwise the same rule as video.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
_TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[_ T](\d{2})[_:.-](\d{2})[_:.-](\d{2})")


def timestamp_from_name(name: str) -> datetime | None:
    m = _TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime(*map(int, m.groups()))
    except ValueError:
        return None


def iter_frames(
    source: str,
    start_time: datetime | None = None,
    seconds_per_frame: float | None = None,
    every: int = 1,
    max_frames: int | None = None,
) -> Iterator[tuple[int, datetime, np.ndarray]]:
    start_time = start_time or datetime.now().replace(microsecond=0)
    p = Path(source)
    yielded = 0
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT)
        stamps = [timestamp_from_name(f.name) for f in files]
        if all(stamps):
            order = sorted(range(len(files)), key=lambda i: stamps[i])
            files, stamps = [files[i] for i in order], [stamps[i] for i in order]
        spf = seconds_per_frame or 1.0
        for i in range(0, len(files), every):
            img = cv2.imread(str(files[i]))
            if img is None:
                continue
            ts = stamps[i] or start_time + timedelta(seconds=i * spf)
            yield i, ts, img
            yielded += 1
            if max_frames and yielded >= max_frames:
                return
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    spf = seconds_per_frame or 1.0 / fps
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield i, start_time + timedelta(seconds=i * spf), frame
                yielded += 1
                if max_frames and yielded >= max_frames:
                    break
            i += 1
    finally:
        cap.release()


def first_frame(source: str) -> np.ndarray:
    for _, _, f in iter_frames(source, max_frames=1):
        return f
    raise RuntimeError(f"No frames in {source}")
