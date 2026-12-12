"""Stretch goal: track density over time and flag the RATE of increase.

    python monitor_video.py --video plaza.mp4 --weights outputs/cnn/light_partA.pt
    python monitor_video.py --simulate-pan assets/demo_inputs/haram_last_day.jpg \
        --weights outputs/cnn/light_partA.pt          # no video handy: synthetic test clip

Every sampled frame gets a count and a density map. The script then smooths the
count, fits a line to the last --window seconds and reports the slope in people
per minute and in % per minute. It also projects when the densest 10% of the
crowd will reach the OVERCROWDED threshold at the current rate, which is the
early-warning signal the brief asks for.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from crowd.estimators import load_estimator
from crowd.safety import LEVEL_NAMES, analyse, render
from infer import add_safety_args, config_from_args


class RateTracker:
    """Smoothed count and least-squares slope over a sliding time window."""

    def __init__(self, window_s: float = 10.0, ema: float = 0.5):
        self.window_s, self.ema = window_s, ema
        self.buf: deque = deque()
        self.smooth: dict[str, float] = {}

    def update(self, t: float, **values: float) -> dict[str, float]:
        for k, v in values.items():
            self.smooth[k] = v if k not in self.smooth else self.ema * v + (1 - self.ema) * self.smooth[k]
        self.buf.append((t, dict(self.smooth)))
        while self.buf and t - self.buf[0][0] > self.window_s:
            self.buf.popleft()
        rates = {}
        if len(self.buf) >= 3 and self.buf[-1][0] - self.buf[0][0] >= 0.5 * self.window_s:
            ts = np.array([b[0] for b in self.buf])
            for k in values:
                ys = np.array([b[1][k] for b in self.buf])
                rates[k] = float(np.polyfit(ts - ts[0], ys, 1)[0]) * 60.0  # per minute
        else:
            rates = {k: 0.0 for k in values}
        return rates


def upscale_for_display(frame, rep, min_width: int = 960):
    """Small frames get enlarged before drawing so the text stays readable.
    Estimation already ran on the original frame."""
    h, w = frame.shape[:2]
    if w >= min_width:
        return frame, rep
    size = (min_width, int(round(h * min_width / w)))
    return (cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC),
            replace(rep, ppm2=cv2.resize(rep.ppm2, size, interpolation=cv2.INTER_LINEAR),
                    levels=cv2.resize(rep.levels.astype(np.int16), size, interpolation=cv2.INTER_NEAREST).astype(np.int8)))


def trend_label(pct_per_min: float, rising: float, fast: float) -> str:
    if pct_per_min >= fast:
        return "RISING FAST"
    if pct_per_min >= rising:
        return "RISING"
    if pct_per_min <= -rising:
        return "FALLING"
    return "STEADY"


def simulated_pan(path: str, seconds: float = 60.0, fps: float = 2.0, crop_frac: float = 0.35,
                  end_xy=(0.22, 0.42)):
    """Yield frames panning across a still photo from its sparse lower-right corner
    toward the dense centre. The crop keeps its size (no zoom), so the ground scale
    stays roughly constant. Synthetic: only for exercising the rate logic."""
    img = cv2.imread(path)
    h, w = img.shape[:2]
    cw = int(w * crop_frac); ch = int(cw * 3 / 4)
    start = np.array([w - cw, h - ch], float)
    end = np.array([w * end_xy[0], h * end_xy[1]], float)
    n = int(seconds * fps)
    for i in range(n):
        a = 0.5 - 0.5 * np.cos(np.pi * i / max(n - 1, 1))  # ease in/out
        x, y = (start + a * (end - start)).astype(int)
        yield i / fps, img[y:y + ch, x:x + cw].copy()


def video_frames(path: str, sample_fps: float):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / fps, frame
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--simulate-pan", metavar="IMAGE")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sample-fps", type=float, default=2.0, help="frames analysed per second of video")
    ap.add_argument("--window", type=float, default=10.0, help="seconds used to estimate the rate")
    ap.add_argument("--rising", type=float, default=10.0, help="%%/min to flag RISING")
    ap.add_argument("--rising-fast", type=float, default=25.0, help="%%/min to flag RISING FAST")
    ap.add_argument("--out", default="outputs/monitor")
    add_safety_args(ap)
    args = ap.parse_args()

    est = load_estimator(args.weights)
    cfg = config_from_args(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    name = Path(args.video or args.simulate_pan).stem + ("_simulated" if args.simulate_pan else "")
    frames = video_frames(args.video, args.sample_fps) if args.video else \
        simulated_pan(args.simulate_pan, fps=args.sample_fps)

    tracker = RateTracker(args.window)
    rows, writer = [], None
    for t, frame in frames:
        rep = analyse(est.density(frame), cfg)
        crowd = rep.ppm2[rep.levels >= 0]
        p90 = float(np.percentile(crowd, 90)) if crowd.size else 0.0
        rates = tracker.update(t, count=rep.count, p90=p90)
        cnt = tracker.smooth["count"]
        pct = 100.0 * rates["count"] / max(cnt, 1.0)
        trend = trend_label(pct, args.rising, args.rising_fast)
        eta = None
        if trend.startswith("RISING") and rates["p90"] > 0 and tracker.smooth["p90"] < cfg.overcrowded_ppm2:
            eta = 60.0 * (cfg.overcrowded_ppm2 - tracker.smooth["p90"]) / rates["p90"]
        lines = [f"t={t:5.1f}s  trend {trend}: {rates['count']:+.0f} people/min ({pct:+.0f}%/min)",
                 f"densest 10%: {p90:.1f} p/m2" + (f"  -> overcrowded in ~{eta:.0f}s at this rate" if eta and eta < 600 else "")]
        if args.simulate_pan:
            lines.append("SIMULATED: camera pan over a still photo")
        vis = render(*upscale_for_display(frame, rep), cfg, title=f"{est.name}", extra_lines=lines)
        if trend == "RISING FAST":
            cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (40, 40, 230), 12)
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{name}_{est.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.sample_fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        rows.append({"t": round(t, 2), "count": round(rep.count, 1), "count_smooth": round(cnt, 1),
                     "rate_per_min": round(rates["count"], 1), "pct_per_min": round(pct, 1),
                     "p90_ppm2": round(p90, 2), "level": LEVEL_NAMES[rep.overall], "trend": trend,
                     "eta_overcrowded_s": None if eta is None else round(eta, 1)})
        print(json.dumps(rows[-1]), flush=True)
    if writer:
        writer.release()
    with open(out / f"{name}_{est.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plot_timeline(rows, out / f"{name}_{est.name}_timeline.png", args)


def plot_timeline(rows, path, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["t"] for r in rows]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    a1.plot(t, [r["count"] for r in rows], color="#9aa5b1", lw=1, label="per-frame count")
    a1.plot(t, [r["count_smooth"] for r in rows], color="#1f4e79", lw=2, label="smoothed")
    a1.set_ylabel("people in view"); a1.legend(loc="upper left", frameon=False)
    pct = [r["pct_per_min"] for r in rows]
    a2.plot(t, pct, color="#1f4e79", lw=2)
    a2.axhline(args.rising, color="#e0a800", ls="--", lw=1, label=f"rising ({args.rising:g}%/min)")
    a2.axhline(args.rising_fast, color="#c0392b", ls="--", lw=1, label=f"rising fast ({args.rising_fast:g}%/min)")
    for r in rows:
        if r["trend"] == "RISING FAST":
            a2.axvspan(r["t"] - 0.25, r["t"] + 0.25, color="#c0392b", alpha=0.12, lw=0)
    a2.set_ylabel("rate of change (%/min)"); a2.set_xlabel("time (s)"); a2.legend(loc="upper left", frameon=False)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
