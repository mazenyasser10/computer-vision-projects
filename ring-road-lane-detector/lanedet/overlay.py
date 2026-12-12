"""Drawing helpers for the annotated output video."""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import DetectorConfig, FrameResult, roi_polygon


def draw(frame: np.ndarray, res: FrameResult, cfg: DetectorConfig, show_debug: bool = False) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    y_bot, y_top = int(cfg.roi_bottom_y * h), int(cfg.roi_top_y * h)

    if show_debug:
        cv2.polylines(out, roi_polygon(out.shape, cfg), True, (255, 255, 0), 1)
        for x1, y1, x2, y2 in res.debug.get("left_segs", []):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 1)
        for x1, y1, x2, y2 in res.debug.get("right_segs", []):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 1)

    if res.left is not None and res.right is not None:
        poly = np.array([[res.left.x_at(y_bot), y_bot], [res.left.x_at(y_top), y_top],
                         [res.right.x_at(y_top), y_top], [res.right.x_at(y_bot), y_bot]], np.int32)
        fill = out.copy()
        cv2.fillPoly(fill, [poly], (0, 0, 255) if res.departure_warning else (0, 180, 0))
        out = cv2.addWeighted(fill, 0.3, out, 0.7, 0)

    for line, ok in ((res.left, res.left_measured), (res.right, res.right_measured)):
        if line is None:
            continue
        colour = (0, 255, 0) if ok else (0, 165, 255)   # orange = held from previous frames
        cv2.line(out, (int(line.x_at(y_bot)), y_bot), (int(line.x_at(y_top)), y_top), colour, 4)

    # car centre marker
    cx = int(w * cfg.camera_center_x)
    cv2.line(out, (cx, y_bot - 15), (cx, y_bot + 5), (255, 255, 255), 2)

    if res.vehicle_box is not None:
        x1, y1, x2, y2 = res.vehicle_box
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 128, 0), 2)
        cv2.putText(out, "vehicle edge", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)

    if res.offset_m is not None:
        side = "right" if res.offset_m > 0 else "left"
        txt = f"offset {abs(res.offset_m):.2f} m {side}"
        cv2.putText(out, txt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if res.departure_warning:
            cv2.putText(out, "LANE DEPARTURE", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    else:
        cv2.putText(out, "lane not found", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    return out
