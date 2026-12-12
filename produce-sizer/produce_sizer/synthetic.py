"""Synthetic test data: a ray-cast pinhole camera with lens distortion.

Renders (a) chessboard views for calibration and (b) top-ish views of
ellipsoidal "fruit" lying on a table next to a printed ArUco marker, with
exact ground-truth sizes. Because the fruit are real 3-D ellipsoids, the
renders also exercise the parallax/height correction.

This is only for testing the code without photos; real photos are needed
for the actual project (see README).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .reference import ARUCO_DICT

W, H = 1600, 1200
K_TRUE = np.array([[1350.0, 0, 805.0], [0, 1350.0, 596.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.18, 0.06, 0.0005, -0.0004, 0.0])


@dataclass
class Fruit:
    x_mm: float
    y_mm: float
    length_mm: float   # 2a, along yaw direction
    width_mm: float    # 2b
    height_mm: float   # 2c (thickness)
    yaw_deg: float
    bgr: tuple[int, int, int]
    kind: str = "tomato"


def look_at(cam_pos: np.ndarray, target: np.ndarray, roll_deg: float = 0.0):
    """R, t (world->camera) for a camera at cam_pos looking at target.
    World frame = plane frame: X right, Y down, Z into the table."""
    z = target - cam_pos
    z /= np.linalg.norm(z)
    up = np.array([0, -1.0, 0])  # image "up" ~ -Y of the table
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    r = np.radians(roll_deg)
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    R = Rz @ R
    t = -R @ cam_pos
    return R, t


def _pixel_rays(K, dist, R, t):
    """Per-pixel ray origin (world) and directions (world) for a distorted camera."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, dist, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-9))
    n = n.reshape(-1, 2)
    d_cam = np.hstack([n, np.ones((len(n), 1))])
    d = d_cam @ R            # = (R^T d_cam^T)^T
    C = -R.T @ t
    return C, d


def _render(texture_fn, K, dist, R, t, fruits=(), light=np.array([0.3, -0.4, -1.0]),
            rng=None, noise=2.0):
    C, d = _pixel_rays(K, dist, R, t)
    lam_plane = -C[2] / d[:, 2]
    lam_plane[lam_plane <= 0] = np.inf
    X = C[0] + lam_plane * d[:, 0]
    Y = C[1] + lam_plane * d[:, 1]
    img = texture_fn(X, Y).astype(np.float64)       # (N,3)

    light = light / np.linalg.norm(light)
    # soft contact shadows: darken plane near fruit, offset away from the light
    for f in fruits:
        a, b = f.length_mm / 2, f.width_mm / 2
        sx, sy = f.x_mm - light[0] * f.height_mm * 0.4, f.y_mm - light[1] * f.height_mm * 0.4
        yaw = np.radians(f.yaw_deg)
        dx, dy = X - sx, Y - sy
        lx = dx * np.cos(yaw) + dy * np.sin(yaw)
        ly = -dx * np.sin(yaw) + dy * np.cos(yaw)
        r = np.sqrt((lx / (a * 1.05)) ** 2 + (ly / (b * 1.05)) ** 2)
        img *= (1.0 - 0.35 * np.clip(1.25 - r, 0, 1))[:, None]

    best = lam_plane.copy()
    for f in fruits:
        a, b, c = f.length_mm / 2, f.width_mm / 2, f.height_mm / 2
        yaw = np.radians(f.yaw_deg)
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        centre = np.array([f.x_mm, f.y_mm, -c])     # resting on the table (Z<0 is up)
        o = Rz.T @ (C - centre)
        dl = d @ Rz                                    # (Rz^T d^T)^T
        s = np.array([1 / a, 1 / b, 1 / c])
        o2, d2 = o * s, dl * s
        A = (d2 ** 2).sum(1)
        B = 2 * (d2 @ o2)
        Cc = (o2 ** 2).sum() - 1
        disc = B * B - 4 * A * Cc
        hit = disc > 0
        lam = np.full(len(d), np.inf)
        lam[hit] = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
        lam[lam <= 0] = np.inf
        front = lam < best
        if not front.any():
            continue
        best[front] = lam[front]
        p = o + lam[front, None] * dl[front]          # local hit point
        nrm = p * s * s
        nrm = nrm @ Rz.T
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        diff = np.clip(-(nrm @ light), 0, 1)
        view = -d[front] / np.linalg.norm(d[front], axis=1, keepdims=True)
        refl = 2 * (nrm @ -light)[:, None] * nrm + light
        spec = np.clip((refl * view).sum(1), 0, 1) ** 40
        base = np.array(f.bgr, np.float64)
        col = base * (0.55 + 0.6 * diff)[:, None] + 255 * 0.5 * spec[:, None]
        img[front] = col

    if rng is not None and noise > 0:
        img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8).reshape(H, W, 3)


def chessboard_texture(cols=10, rows=7, square=25.0):
    """Board with (cols-1)x(rows-1) inner corners, origin at its top-left."""
    def fn(X, Y):
        out = np.full((len(X), 3), 140.0)
        inside = (X >= -square) & (X < cols * square + square) & (Y >= -square) & (Y < rows * square + square)
        out[inside] = 250.0
        on = (X >= 0) & (X < cols * square) & (Y >= 0) & (Y < rows * square)
        ix = np.floor(X / square).astype(np.int64)
        iy = np.floor(Y / square).astype(np.int64)
        black = on & (((ix + iy) % 2) == 0)
        out[black] = 20.0
        return out
    return fn


def table_texture(marker_mm=50.0, marker_id=0, table_bgr=(205, 212, 218), rng=None):
    """Light table/paper with a printed ArUco marker (with quiet zone) at origin."""
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    res = 400
    m = cv2.aruco.generateImageMarker(d, marker_id, res).astype(np.float64)
    # subtle paper grain
    grain = None
    if rng is not None:
        grain = cv2.GaussianBlur(rng.normal(0, 1, (256, 256)), (0, 0), 3)
        grain = grain / (np.abs(grain).max() + 1e-9) * 6.0
    q = marker_mm * 0.25   # quiet zone (white margin) width

    def fn(X, Y):
        out = np.tile(np.array(table_bgr, np.float64), (len(X), 1))
        if grain is not None:
            gi = (np.nan_to_num(X, posinf=0, neginf=0).astype(np.int64) % 256)
            gj = (np.nan_to_num(Y, posinf=0, neginf=0).astype(np.int64) % 256)
            out += grain[gj, gi][:, None]
        white = (X >= -q) & (X < marker_mm + q) & (Y >= -q) & (Y < marker_mm + q)
        out[white] = 252.0
        on = (X >= 0) & (X < marker_mm) & (Y >= 0) & (Y < marker_mm)
        ix = np.clip((X[on] / marker_mm * res).astype(np.int64), 0, res - 1)
        iy = np.clip((Y[on] / marker_mm * res).astype(np.int64), 0, res - 1)
        v = m[iy, ix]
        out[on] = np.where(v[:, None] > 127, 250.0, 15.0)
        return out
    return fn


TOMATO_COLORS = {  # BGR, approximate stages
    "green": (60, 150, 90), "turning": (50, 140, 210), "red": (40, 50, 200),
}


def make_dataset(out_dir: str | Path, n_calib: int = 14, n_scenes: int = 6, seed: int = 0,
                 marker_mm: float = 50.0) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "calib").mkdir(parents=True, exist_ok=True)
    (out / "scenes").mkdir(parents=True, exist_ok=True)

    board = chessboard_texture()
    centre = np.array([125.0, 87.5, 0.0])
    for i in range(n_calib):
        dist_mm = rng.uniform(380, 650)
        theta = np.radians(rng.uniform(0, 40))
        phi = rng.uniform(0, 2 * np.pi)
        pos = centre + dist_mm * np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), -np.cos(theta)])
        tgt = centre + np.array([rng.uniform(-40, 40), rng.uniform(-30, 30), 0])
        R, t = look_at(pos, tgt, roll_deg=rng.uniform(-20, 20))
        img = _render(board, K_TRUE, DIST_TRUE, R, t, rng=rng)
        cv2.imwrite(str(out / "calib" / f"calib_{i:02d}.png"), img)

    truth = {"K": K_TRUE.tolist(), "dist": DIST_TRUE.tolist(), "marker_mm": marker_mm,
             "chessboard": {"inner_corners": [9, 6], "square_mm": 25.0}, "scenes": {}}
    for s in range(n_scenes):
        fruits: list[Fruit] = []
        tries = 0
        while len(fruits) < 5 and tries < 500:
            tries += 1
            kind = "tomato" if rng.random() < 0.6 else "date"
            if kind == "tomato":
                wdt = rng.uniform(45, 80)
                L = wdt * rng.uniform(1.0, 1.12)
                hgt = wdt * rng.uniform(0.85, 1.0)
                stage = rng.choice(list(TOMATO_COLORS))
                bgr = TOMATO_COLORS[stage]
            else:
                wdt = rng.uniform(18, 26)
                L = wdt * rng.uniform(1.5, 2.1)
                hgt = wdt
                stage = "tamr"
                bgr = (25, 45, 85)
            x, y = rng.uniform(-150, 210), rng.uniform(-110, 170)
            # keep clear of the marker + quiet zone and of other fruit
            if (-0.5 * marker_mm - L / 2 < x < 1.5 * marker_mm + L / 2
                    and -0.5 * marker_mm - L / 2 < y < 1.5 * marker_mm + L / 2):
                continue
            if any(np.hypot(x - f.x_mm, y - f.y_mm) < (L + f.length_mm) / 2 + 12 for f in fruits):
                continue
            f = Fruit(float(x), float(y), float(L), float(wdt), float(hgt),
                      float(rng.uniform(0, 180)), tuple(int(c) for c in bgr), kind)
            f.stage = str(stage)  # type: ignore[attr-defined]
            fruits.append(f)

        cam_h = rng.uniform(450, 650)
        tilt = np.radians(rng.uniform(0, 20))
        phi = rng.uniform(0, 2 * np.pi)
        tgt = np.array([30.0, 30.0, 0.0])
        pos = tgt + cam_h / np.cos(tilt) * np.array([np.sin(tilt) * np.cos(phi), np.sin(tilt) * np.sin(phi), -np.cos(tilt)])
        R, t = look_at(pos, tgt, roll_deg=rng.uniform(-15, 15))
        img = _render(table_texture(marker_mm, rng=rng), K_TRUE, DIST_TRUE, R, t, fruits, rng=rng)
        name = f"scene_{s:02d}.png"
        cv2.imwrite(str(out / "scenes" / name), img)
        truth["scenes"][name] = {
            "camera_pos_mm": pos.tolist(),
            "fruits": [dict(asdict(f), stage=getattr(f, "stage", "")) for f in fruits],
        }
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return truth
