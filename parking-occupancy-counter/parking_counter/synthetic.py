"""Synthetic fixed-camera car-park clip with ground truth.

Not a substitute for real footage, but it lets the whole pipeline (bay ROIs -> cues -> smoothing
-> logging -> chart -> evaluation) run end to end with no download, and it has exact labels.

What it simulates:
* a 2 x 8 bay lot drawn top-down, then warped by a homography to look like an angled camera
* a compressed day (default 07:00-21:00, one frame per 30 s) with campus-like demand peaks
* cars arriving/leaving per bay, random colours (including dark and grey ones)
* time-of-day lighting, drifting cloud shadows, sensor noise
* occasional cars driving down the aisle (they clip the bay fronts: the smoother must ignore them)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .bays import Bay, save_bays

CANVAS = (1000, 700)  # top-down canvas (w, h)
FRAME = (960, 540)  # camera frame (w, h)
BAY_W, BAY_H = 100, 180
ROWS = {"A": 80, "B": 440}  # top y of each row
X0 = 100
N_PER_ROW = 8

CAR_COLOURS = [
    (40, 40, 40), (25, 25, 30), (200, 200, 205), (235, 235, 235), (120, 120, 125),
    (30, 30, 150), (140, 60, 20), (40, 110, 40), (20, 120, 200), (90, 70, 60),
]


@dataclass
class SyntheticConfig:
    start: datetime = datetime(2026, 12, 12, 7, 0, 0)
    hours: float = 14.0
    seconds_per_frame: float = 30.0
    fps: int = 20
    seed: int = 7
    aisle_cars_per_hour: float = 3.0
    noise_sigma: float = 4.0


def _homography() -> np.ndarray:
    w, h = CANVAS
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # Far edge narrower than the near edge: a camera looking down at roughly 45 degrees.
    dst = np.float32([[230, 40], [730, 40], [940, 530], [20, 530]])
    return cv2.getPerspectiveTransform(src, dst)


def canvas_bays() -> list[tuple[str, np.ndarray]]:
    out = []
    for row, y in ROWS.items():
        for i in range(N_PER_ROW):
            x = X0 + i * BAY_W
            out.append((f"{row}{i + 1}", np.float32([[x, y], [x + BAY_W, y], [x + BAY_W, y + BAY_H], [x, y + BAY_H]])))
    return out


def camera_bays(H: np.ndarray | None = None) -> list[Bay]:
    H = _homography() if H is None else H
    return [
        Bay(bid, np.round(cv2.perspectiveTransform(q[None], H)[0]).astype(np.int32)) for bid, q in canvas_bays()
    ]


def _base_lot(rng: np.random.Generator) -> np.ndarray:
    w, h = CANVAS
    noise = rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    lot = np.clip(95 + 6 * noise + rng.normal(0, 2, (h, w)), 0, 255).astype(np.uint8)
    lot = cv2.cvtColor(lot, cv2.COLOR_GRAY2BGR)
    for _ in range(25):  # oil stains and patches
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        ax = (int(rng.uniform(8, 30)), int(rng.uniform(5, 18)))
        cv2.ellipse(lot, c, ax, rng.uniform(0, 180), 0, 360, (75, 75, 78), -1, cv2.LINE_AA)
    lot = cv2.GaussianBlur(lot, (5, 5), 0)
    white = (225, 225, 225)
    for _, q in canvas_bays():
        x0, y0 = q[0]
        x1, y1 = q[2]
        cv2.line(lot, (int(x0), int(y0)), (int(x0), int(y1)), white, 4)
        cv2.line(lot, (int(x1), int(y0)), (int(x1), int(y1)), white, 4)
    for y in ROWS.values():
        cv2.line(lot, (X0, y), (X0 + N_PER_ROW * BAY_W, y), white, 4)
    # dashed centre line of the aisle
    ya = (ROWS["A"] + BAY_H + ROWS["B"]) // 2
    for x in range(X0, X0 + N_PER_ROW * BAY_W, 60):
        cv2.line(lot, (x, ya), (x + 30, ya), (60, 200, 230), 3)
    return lot


def _draw_car(img, cx, cy, colour, vertical=True, length=150, width=76):
    """Draw a simple top-down car centred at (cx, cy) on the canvas."""
    L, W = (int(length), int(width)) if vertical else (int(width), int(length))
    x0, y0 = int(cx - W / 2), int(cy - L / 2)
    shadow = img.copy()
    cv2.rectangle(shadow, (x0 + 8, y0 + 10), (x0 + W + 8, y0 + L + 10), (30, 30, 30), -1)
    cv2.addWeighted(shadow, 0.45, img, 0.55, 0, img)
    cv2.rectangle(img, (x0, y0), (x0 + W, y0 + L), colour, -1, cv2.LINE_AA)
    dark = tuple(int(c * 0.6) for c in colour)
    cv2.rectangle(img, (x0, y0), (x0 + W, y0 + L), dark, 2, cv2.LINE_AA)
    glass = (50, 45, 40)
    if vertical:
        cv2.rectangle(img, (x0 + 8, y0 + int(L * 0.22)), (x0 + W - 8, y0 + int(L * 0.38)), glass, -1)
        cv2.rectangle(img, (x0 + 8, y0 + int(L * 0.72)), (x0 + W - 8, y0 + int(L * 0.82)), glass, -1)
        roof = tuple(min(255, int(c * 1.15) + 10) for c in colour)
        cv2.rectangle(img, (x0 + 10, y0 + int(L * 0.40)), (x0 + W - 10, y0 + int(L * 0.70)), roof, -1)
        for wy in (0.15, 0.8):  # wheels peeking out
            cv2.rectangle(img, (x0 - 3, y0 + int(L * wy)), (x0 + 3, y0 + int(L * wy) + 18), (15, 15, 15), -1)
            cv2.rectangle(img, (x0 + W - 3, y0 + int(L * wy)), (x0 + W + 3, y0 + int(L * wy) + 18), (15, 15, 15), -1)
    else:
        cv2.rectangle(img, (x0 + int(W * 0.62), y0 + 8), (x0 + int(W * 0.78), y0 + L - 8), glass, -1)
        cv2.rectangle(img, (x0 + int(W * 0.18), y0 + 8), (x0 + int(W * 0.28), y0 + L - 8), glass, -1)


def _demand(hour: float) -> float:
    """Arrival intensity by hour of day: morning and early-afternoon peaks, quiet evening."""
    return 0.15 + 0.9 * np.exp(-((hour - 9.5) / 1.4) ** 2) + 0.6 * np.exp(-((hour - 14.0) / 1.6) ** 2)


def _brightness(hour: float) -> float:
    return float(np.clip(0.45 + 0.6 * np.sin(np.pi * (hour - 6.0) / 13.0), 0.35, 1.05))


def generate(out_dir: str | Path, cfg: SyntheticConfig | None = None) -> dict:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    H = _homography()
    lot = _base_lot(rng)
    bays = canvas_bays()
    cam_bays = camera_bays(H)
    save_bays(out / "bays.json", cam_bays, FRAME)
    # empty-lot reference frame (morning light), useful for per-bay threshold calibration
    empty = cv2.warpPerspective(lot, H, FRAME, borderValue=(70, 90, 70))
    cv2.imwrite(str(out / "empty_lot.png"), _finish(empty, _brightness(9.0), rng, cfg.noise_sigma))

    n_frames = int(cfg.hours * 3600 / cfg.seconds_per_frame)
    writer = cv2.VideoWriter(str(out / "parking_day.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps, FRAME)
    gt_f = (out / "ground_truth.csv").open("w", newline="")
    gt = csv.writer(gt_f)
    gt.writerow(["frame", "timestamp"] + [b for b, _ in bays])

    occupied = np.zeros(len(bays), bool)
    cars: list[dict | None] = [None] * len(bays)
    aisle: list[dict] = []
    clouds: list[dict] = []
    dt_h = cfg.seconds_per_frame / 3600
    ya = (ROWS["A"] + BAY_H + ROWS["B"]) // 2
    for f in range(n_frames):
        ts = cfg.start + timedelta(seconds=f * cfg.seconds_per_frame)
        hour = ts.hour + ts.minute / 60 + ts.second / 3600
        # --- bay arrivals / departures
        for k in range(len(bays)):
            if occupied[k]:
                mean_stay_h = 1.5 if hour < 17 else 0.6
                if rng.random() < dt_h / mean_stay_h:
                    occupied[k] = False
                    cars[k] = None
            elif rng.random() < 1.3 * _demand(hour) * dt_h:
                occupied[k] = True
                cars[k] = {
                    "colour": CAR_COLOURS[rng.integers(len(CAR_COLOURS))],
                    "dx": rng.uniform(-6, 6), "dy": rng.uniform(-8, 8),
                    "L": rng.uniform(140, 160), "W": rng.uniform(70, 80),
                }
        # --- aisle traffic (a car crossing takes a few frames)
        if rng.random() < cfg.aisle_cars_per_hour * dt_h:
            aisle.append({"x": -80.0, "v": rng.uniform(120, 220), "colour": CAR_COLOURS[rng.integers(len(CAR_COLOURS))],
                          "y": ya + rng.uniform(-30, 30)})
        # --- clouds
        if rng.random() < 1.5 * dt_h:
            clouds.append({"x": -300.0, "y": rng.uniform(0, CANVAS[1]), "r": rng.uniform(150, 300),
                           "v": rng.uniform(60, 140), "k": rng.uniform(0.15, 0.3)})

        img = lot.copy()
        for k, (_, q) in enumerate(bays):
            if occupied[k]:
                c = cars[k]
                cx, cy = q[:, 0].mean() + c["dx"], q[:, 1].mean() + c["dy"]
                _draw_car(img, cx, cy, c["colour"], True, c["L"], c["W"])
        for a in aisle:
            _draw_car(img, a["x"], a["y"], a["colour"], vertical=False)
            a["x"] += a["v"]
        aisle = [a for a in aisle if a["x"] < CANVAS[0] + 100]
        if clouds:  # soft cloud shadows, built at 1/8 resolution for speed
            small = np.ones((CANVAS[1] // 8, CANVAS[0] // 8), np.float32)
            for c in clouds:
                m = np.zeros_like(small)
                cv2.circle(m, (int(c["x"] / 8), int(c["y"] / 8)), int(c["r"] / 8), 1.0, -1)
                small -= c["k"] * cv2.GaussianBlur(m, (0, 0), c["r"] / 24)
                c["x"] += c["v"]
            shade = cv2.resize(small, CANVAS, interpolation=cv2.INTER_LINEAR)
            img = np.clip(img.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
        clouds = [c for c in clouds if c["x"] < CANVAS[0] + 400]

        frame = cv2.warpPerspective(img, H, FRAME, borderValue=(70, 90, 70))
        frame = _finish(frame, _brightness(hour), rng, cfg.noise_sigma)
        writer.write(frame)
        gt.writerow([f, ts.isoformat(timespec="seconds")] + occupied.astype(int).tolist())

    writer.release()
    gt_f.close()
    meta = {
        "video": "parking_day.mp4",
        "bays": "bays.json",
        "ground_truth": "ground_truth.csv",
        "empty_reference": "empty_lot.png",
        "start_time": cfg.start.isoformat(),
        "seconds_per_frame": cfg.seconds_per_frame,
        "frames": n_frames,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _finish(frame, brightness, rng, sigma):
    f = frame.astype(np.float32) * brightness
    if brightness < 0.7:  # warm dusk/dawn tint
        f *= np.array([0.9, 0.97, 1.08], np.float32)
    f += rng.normal(0, sigma, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)
