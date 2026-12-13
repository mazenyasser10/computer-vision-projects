"""Overlay drawing for the annotated output video."""
from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np

from .bays import Bay

GREEN = (60, 200, 60)
RED = (40, 40, 230)


def draw_overlay(
    frame: np.ndarray,
    bays: list[Bay],
    state: np.ndarray,
    score: np.ndarray | None = None,
    ts: datetime | None = None,
    alpha: float = 0.35,
) -> np.ndarray:
    out = frame.copy()
    fill = frame.copy()
    for b, occ in zip(bays, state):
        cv2.fillPoly(fill, [b.polygon], RED if occ else GREEN)
    cv2.addWeighted(fill, alpha, out, 1 - alpha, 0, out)
    for k, (b, occ) in enumerate(zip(bays, state)):
        cv2.polylines(out, [b.polygon], True, RED if occ else GREEN, 2, cv2.LINE_AA)
        cx, cy = b.centroid
        label = b.id if score is None else f"{b.id} {score[k]:.2f}"
        _text(out, label, (cx - 4 * len(label), cy + 4), 0.4)
    free = int((~np.asarray(state, bool)).sum())
    total = len(bays)
    banner = f"Free {free}/{total}   Occupied {total - free}"
    if ts is not None:
        banner = f"{ts:%Y-%m-%d %H:%M:%S}   " + banner
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(out, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _text(img, s, org, scale):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
