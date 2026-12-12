"""Run the lane & vehicle-edge detector on a video or image.

    python detect.py --input clip.mp4 --output outputs/clip_annotated.mp4 --csv outputs/clip.csv
    python detect.py --input frame.jpg --output outputs/frame.png --debug
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from lanedet import DetectorConfig, LaneDetector
from lanedet.overlay import draw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_config(a) -> DetectorConfig:
    cfg = DetectorConfig()
    if a.night:
        cfg.use_clahe = True
        cfg.use_color_mask = True
        cfg.canny_low, cfg.canny_high = 30, 90
    for name in ("roi_top_y", "canny_low", "canny_high", "lane_width_m", "warn_offset_m"):
        v = getattr(a, name)
        if v is not None:
            setattr(cfg, name, v)
    if a.no_vehicle:
        cfg.detect_vehicle_edges = False
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--csv", help="per-frame results (offset, warning, which sides were measured)")
    ap.add_argument("--debug", action="store_true", help="draw ROI and raw Hough segments")
    ap.add_argument("--night", action="store_true", help="night preset: CLAHE + white/yellow mask + lower Canny")
    ap.add_argument("--roi-top-y", dest="roi_top_y", type=float)
    ap.add_argument("--canny-low", dest="canny_low", type=int)
    ap.add_argument("--canny-high", dest="canny_high", type=int)
    ap.add_argument("--lane-width-m", dest="lane_width_m", type=float)
    ap.add_argument("--warn-offset-m", dest="warn_offset_m", type=float)
    ap.add_argument("--no-vehicle", action="store_true", help="disable the vehicle-edge cue")
    a = ap.parse_args()

    cfg = build_config(a)
    det = LaneDetector(cfg)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if Path(a.input).suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(a.input)
        if frame is None:
            raise SystemExit(f"cannot read {a.input}")
        cv2.imwrite(str(out), draw(frame, det.process(frame), cfg, a.debug))
        print("wrote", out)
        return

    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.process(frame)
        vw.write(draw(frame, res, cfg, a.debug))
        rows.append({"frame": i, "left_measured": int(res.left_measured), "right_measured": int(res.right_measured),
                     "left_x_bottom": "" if res.left is None else round(res.left.x_at(cfg.roi_bottom_y * h), 1),
                     "right_x_bottom": "" if res.right is None else round(res.right.x_at(cfg.roi_bottom_y * h), 1),
                     "offset_m": "" if res.offset_m is None else round(res.offset_m, 3),
                     "departure_warning": int(res.departure_warning),
                     "vehicle_cue": int(res.vehicle_box is not None)})
        i += 1
    vw.release()
    print(f"wrote {out} ({i} frames)")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
