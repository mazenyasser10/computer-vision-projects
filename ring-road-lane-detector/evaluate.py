"""Robustness report across clips (stretch goal: day vs night).

For every clip it reports
  * detection rate   - % frames where both lane lines were measured (not just held)
  * availability     - % frames with a lane estimate (measured or held by smoothing)
  * jitter           - mean |frame-to-frame change| of the lane centre at the bottom row (px)
  * warning rate     - % frames with a lane-departure warning
and, when a ground-truth CSV (<clip>.gt.csv) sits next to the clip,
  * offset MAE (m) and boundary MAE (px) against ground truth
  * warning accuracy vs. ground-truth |offset| > threshold

    python evaluate.py data/synthetic/*.mp4 --report outputs/robustness.md
    python evaluate.py day.mp4 night.mp4 --night-preset-for night.mp4
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from lanedet import DetectorConfig, LaneDetector


def night_config() -> DetectorConfig:
    c = DetectorConfig()
    c.use_clahe, c.use_color_mask = True, True
    c.canny_low, c.canny_high = 30, 90
    return c


def run_clip(path: Path, cfg: DetectorConfig) -> dict:
    gt_path = path.with_suffix(".gt.csv")
    gt = None
    if gt_path.exists():
        with open(gt_path) as f:
            gt = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    det = LaneDetector(cfg)
    cap = cv2.VideoCapture(str(path))
    n = both = avail = warns = 0
    centres, off_err, bnd_err, warn_ok = [], [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h = frame.shape[0]
        r = det.process(frame)
        both += r.left_measured and r.right_measured
        warns += r.departure_warning
        y = h - 1
        if r.left is not None and r.right is not None:
            avail += 1
            centres.append((r.left.x_at(y) + r.right.x_at(y)) / 2)
            if gt is not None and n < len(gt):
                g = gt[n]
                bnd_err += [abs(r.left.x_at(y) - g["left_x_bottom"]), abs(r.right.x_at(y) - g["right_x_bottom"])]
                if r.offset_m is not None:
                    off_err.append(abs(r.offset_m - g["offset_m"]))
        if gt is not None and n < len(gt):
            warn_ok.append(r.departure_warning == (abs(gt[n]["offset_m"]) > cfg.warn_offset_m))
        if r.left is None or r.right is None:
            centres.append(np.nan)
        n += 1
    c = np.array(centres, float)
    jitter = float(np.nanmean(np.abs(np.diff(c)))) if len(c) > 1 else float("nan")
    out = {"clip": path.name, "frames": n,
           "detection_rate": 100 * both / max(n, 1), "availability": 100 * avail / max(n, 1),
           "jitter_px": jitter, "warning_rate": 100 * warns / max(n, 1)}
    if gt is not None:
        out.update(offset_mae_m=float(np.mean(off_err)) if off_err else float("nan"),
                   boundary_mae_px=float(np.mean(bnd_err)) if bnd_err else float("nan"),
                   warning_accuracy=100 * float(np.mean(warn_ok)) if warn_ok else float("nan"))
    return out


def to_markdown(rows: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        cells = [f"{r[k]:.2f}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--night-preset-for", nargs="*", default=None,
                    help="clips to run with the night preset (default: any clip with 'night' in its name)")
    ap.add_argument("--also-baseline", action="store_true",
                    help="also run night clips with the plain day config, to show what the preset buys")
    ap.add_argument("--report", help="write the markdown table here")
    a = ap.parse_args()

    rows = []
    for p in map(Path, a.clips):
        is_night = (p.name in (a.night_preset_for or [])) if a.night_preset_for is not None else "night" in p.name.lower()
        if is_night and a.also_baseline:
            rows.append({"config": "day (baseline)", **run_clip(p, DetectorConfig())})
        rows.append({"config": "night preset" if is_night else "day", **run_clip(p, night_config() if is_night else DetectorConfig())})
    md = to_markdown(rows)
    print(md)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text("# Robustness report\n\n" + md + "\n")
        print("wrote", a.report)


if __name__ == "__main__":
    main()
