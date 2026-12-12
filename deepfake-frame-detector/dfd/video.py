"""Frame sampling from videos."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def sample_frames(path: str | Path, num_frames: int = 16) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, bgr)`` for ``num_frames`` frames spread evenly over the video.

    Falls back to sequential reading when the container does not report a frame count.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            idxs = np.unique(np.linspace(0, total - 1, num=min(num_frames, total)).astype(int))
            for i in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if ok:
                    yield int(i), frame
        else:
            i = 0
            while i < num_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                yield i, frame
                i += 1
    finally:
        cap.release()


def list_videos(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
