"""Synthetic Ring-Road-style dashcam clips with ground truth.

This is NOT a replacement for real footage. It exists so the pipeline can be
run, tested and scored end to end before any real clips are captured, and so
day/night robustness can be measured against a known answer.

Model: flat road, pinhole camera at height `cam_h` looking along the road.
A world point (X lateral, Z forward) maps to
    u = cx + f * X / Z,     v = horizon + f * cam_h / Z
so straight lane boundaries become straight image lines through the vanishing
point, exactly as on a real straight highway.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SynthConfig:
    width: int = 960
    height: int = 540
    fps: int = 25
    seconds: float = 8.0
    night: bool = False
    lanes: int = 4                 # Ring Road is mostly 3-4 lanes per direction
    lane_width_m: float = 3.5
    cam_h: float = 1.3
    focal: float = 700.0
    horizon_frac: float = 0.55
    drift_amp_m: float = 0.9       # ego car weaves this much -> triggers departure warnings
    drift_period_s: float = 6.0
    dash_len_m: float = 3.0
    gap_len_m: float = 6.0
    speed_mps: float = 22.0        # ~80 km/h
    lead_vehicle: bool = True
    seed: int = 0


def _project(X, Z, c: SynthConfig):
    cx, hz = c.width / 2, c.height * c.horizon_frac
    return cx + c.focal * X / Z, hz + c.focal * c.cam_h / Z


def render_frame(t: float, c: SynthConfig, rng: np.random.Generator):
    W, H = c.width, c.height
    hz = int(H * c.horizon_frac)
    img = np.zeros((H, W, 3), np.uint8)
    if c.night:
        img[:hz] = (25, 15, 10)
        road = np.full((H - hz, W, 3), 35, np.uint8)
    else:
        img[:hz] = (220, 190, 150)
        road = np.full((H - hz, W, 3), 95, np.uint8)
    img[hz:] = road

    offset = c.drift_amp_m * np.sin(2 * np.pi * t / c.drift_period_s)   # +ve = car right of centre
    travelled = c.speed_mps * t
    ego = 1    # ego lane index (0 = leftmost)
    # lane boundary k sits at X_k = (k - ego) * lane_w - lane_w/2 - offset
    bounds = [(k - ego) * c.lane_width_m - c.lane_width_m / 2 - offset for k in range(c.lanes + 1)]

    paint = (95, 95, 95) if c.night else (235, 235, 235)
    Z_near, Z_far = c.focal * c.cam_h / (H - hz) * 1.0, 120.0
    for k, X in enumerate(bounds):
        solid = k in (0, c.lanes)
        col = (0, 190, 230) if (k == 0 and not c.night) else paint
        z = Z_near
        period = c.dash_len_m + c.gap_len_m
        if solid:
            spans = [(Z_near, Z_far)]
        else:
            start = Z_near - ((travelled + Z_near) % period)
            spans, z = [], start
            while z < Z_far:
                spans.append((max(z, Z_near), z + c.dash_len_m))
                z += period
        for z0, z1 in spans:
            if z1 <= Z_near:
                continue
            hw = 0.075  # paint half-width (m)
            pts = [_project(X - hw, z0, c), _project(X - hw, z1, c),
                   _project(X + hw, z1, c), _project(X + hw, z0, c)]
            cv2.fillPoly(img, [np.array(pts, np.int32)], col, lineType=cv2.LINE_AA)

    if c.lead_vehicle:
        # lead car in ego lane, distance oscillates 12..30 m
        Zc = 21 + 9 * np.sin(2 * np.pi * t / 9.0)
        Xc = -offset
        x0, yb = _project(Xc - 0.9, Zc, c)
        x1, _ = _project(Xc + 0.9, Zc, c)
        hpx = c.focal * 1.5 / Zc
        body = (40, 40, 160) if not c.night else (25, 25, 50)
        cv2.rectangle(img, (int(x0), int(yb - hpx)), (int(x1), int(yb)), body, -1)
        cv2.rectangle(img, (int(x0), int(yb - 0.08 * hpx)), (int(x1), int(yb + 3)), (10, 10, 10), -1)  # shadow
        lamp = (0, 0, 255)
        r = max(2, int(hpx * 0.08))
        cv2.circle(img, (int(x0 + 2 * r), int(yb - 0.35 * hpx)), r, lamp, -1)
        cv2.circle(img, (int(x1 - 2 * r), int(yb - 0.35 * hpx)), r, lamp, -1)

    if c.night:
        # headlight pool: brighten the near road, leave far road dark
        yy, xx = np.mgrid[0:H, 0:W]
        pool = np.exp(-(((xx - W / 2) / (0.45 * W)) ** 2 + ((yy - H) / (0.35 * H)) ** 2))
        img = np.clip(img * (0.55 + 1.2 * pool[..., None]), 0, 255).astype(np.uint8)

        # oncoming-traffic glare across the median and a few sodium street lights
        for k in range(3):
            gx = int(W * (0.15 + 0.1 * k + 0.05 * np.sin(t * (1 + k))))
            cv2.circle(img, (gx, hz + 4), 6 + 2 * k, (200, 230, 255), -1)
            glare = np.exp(-(((xx - gx) / 60.0) ** 2 + ((yy - hz) / 25.0) ** 2))
            img = np.clip(img + 120 * glare[..., None], 0, 255).astype(np.uint8)
        for sx in (0.08, 0.92):
            cv2.circle(img, (int(W * sx), int(hz * 0.5)), 5, (80, 200, 255), -1)

    noise = rng.normal(0, 14 if c.night else 5, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # ground truth: ego-lane boundaries at the bottom row + lateral offset
    Zb = c.focal * c.cam_h / (H - 1 - hz)
    gt = {"t": t,
          "offset_m": offset,
          "left_x_bottom": _project(bounds[ego], Zb, c)[0],
          "right_x_bottom": _project(bounds[ego + 1], Zb, c)[0]}
    return img, gt


def make_clip(path: str | Path, c: SynthConfig) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(c.seed)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), c.fps, (c.width, c.height))
    rows = []
    for i in range(int(c.seconds * c.fps)):
        img, gt = render_frame(i / c.fps, c, rng)
        vw.write(img)
        rows.append({"frame": i, **gt})
    vw.release()
    with open(path.with_suffix(".gt.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Generate synthetic day/night dashcam clips with ground truth")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()
    for night in (False, True):
        p = make_clip(Path(a.out) / f"synthetic_{'night' if night else 'day'}.mp4",
                      SynthConfig(night=night, seconds=a.seconds, seed=int(night)))
        print("wrote", p, "and", p.with_suffix(".gt.csv"))
