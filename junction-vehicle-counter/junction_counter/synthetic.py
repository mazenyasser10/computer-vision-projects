"""Synthetic top-down four-way junction with exact ground truth.

Used for unit tests and for measuring counting accuracy, which real footage can't give without
hand-labelling every crossing. Vehicles are textured boxes whose size depends on their class, they
drive straight through on four approaches, and every crossing of every counting line is logged.
Also adds sensor noise, a slow global brightness drift and soft shadows so MOG2 and the
morphology have something to deal with.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .counter import CountingLine

W, H = 640, 480
ROAD = 120                    # road width (px), two lanes
CX, CY = W // 2, H // 2
PX_PER_M = 8.0                # ground scale used to generate speeds

# (length, width) in px, colour range; lengths roughly to scale at 8 px/m
SIZES = {"motorcycle": (16, 7), "car": (36, 17), "truck": (56, 22), "bus": (92, 22)}
CLASS_P = {"car": 0.62, "motorcycle": 0.16, "truck": 0.12, "bus": 0.10}


def scene_lines() -> list[CountingLine]:
    m = 150  # distance of each line from the junction centre
    return [
        CountingLine("north", (CX - ROAD // 2, CY - m), (CX + ROAD // 2, CY - m)),
        CountingLine("south", (CX - ROAD // 2, CY + m), (CX + ROAD // 2, CY + m)),
        CountingLine("west", (CX - m - 60, CY - ROAD // 2), (CX - m - 60, CY + ROAD // 2)),
        CountingLine("east", (CX + m + 60, CY - ROAD // 2), (CX + m + 60, CY + ROAD // 2)),
    ]


def homography_points() -> dict:
    """Image<->metre correspondences for the synthetic ground plane (pure scale)."""
    img = [[0, 0], [W, 0], [W, H], [0, H]]
    return {"image_pts": img, "world_pts_m": [[x / PX_PER_M, y / PX_PER_M] for x, y in img]}


def _background(rng: np.random.Generator) -> np.ndarray:
    bg = np.full((H, W, 3), (70, 110, 80), np.uint8)  # grass-ish
    cv2.rectangle(bg, (CX - ROAD // 2, 0), (CX + ROAD // 2, H), (85, 85, 85), -1)
    cv2.rectangle(bg, (0, CY - ROAD // 2), (W, CY + ROAD // 2), (85, 85, 85), -1)
    for y in range(0, H, 30):  # dashed centre lines
        if abs(y - CY) > ROAD // 2:
            cv2.line(bg, (CX, y), (CX, y + 14), (200, 200, 200), 2)
    for x in range(0, W, 30):
        if abs(x - CX) > ROAD // 2:
            cv2.line(bg, (x, CY), (x + 14, CY), (200, 200, 200), 2)
    noise = rng.normal(0, 6, bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


@dataclass
class _Vehicle:
    vid: int
    cls: str
    route: str        # "N" = coming from north going south, etc.
    pos: float        # distance travelled along the route (px)
    speed: float      # px / frame
    color: tuple[int, int, int]

    def rect(self) -> tuple[float, float, float, float]:
        L, Wd = SIZES[self.cls]
        lane = ROAD // 4
        if self.route == "N":   # southbound, west lane in image (drives on the right)
            cx, cy, w, h = CX - lane, -L + self.pos, Wd, L
        elif self.route == "S":
            cx, cy, w, h = CX + lane, H + L - self.pos, Wd, L
        elif self.route == "W":  # eastbound, lower lane
            cx, cy, w, h = -L + self.pos, CY + lane, L, Wd
        else:
            cx, cy, w, h = W + L - self.pos, CY - lane, L, Wd
        return cx - w / 2, cy - h / 2, w, h

    def centre(self) -> tuple[float, float]:
        x, y, w, h = self.rect()
        return x + w / 2, y + h / 2

    def gone(self) -> bool:
        L = SIZES[self.cls][0]
        span = (H if self.route in "NS" else W) + 2 * L
        return self.pos > span


class SyntheticJunction:
    def __init__(self, n_frames: int = 1500, seed: int = 0, spawn_rate: float = 0.025,
                 fps: float = 25.0, shadows: bool = True) -> None:
        self.n_frames, self.fps, self.spawn_rate, self.shadows = n_frames, fps, spawn_rate, shadows
        self.rng = np.random.default_rng(seed)
        self.bg = _background(self.rng)
        # bank of sensor-noise frames (drawing fresh Gaussian noise every frame is slow)
        self._noise = self.rng.normal(0, 4, (16, H, W, 3)).astype(np.float32)
        self.lines = scene_lines()
        self.vehicles: list[_Vehicle] = []
        self.crossings: list[dict] = []          # ground-truth events
        self.speeds_kmh: dict[int, float] = {}
        self._next = 1
        # Simple right-of-way: N/S and E/W alternate every 12 s, but vehicles never stop inside
        # the box. Keeps vehicles from driving through each other.
        self.phase_len = int(12 * fps)

    def _spawn(self, route: str, frame: int) -> None:
        same = [v for v in self.vehicles if v.route == route]
        if same and min(v.pos for v in same) < SIZES["bus"][0] + 40:
            return  # lane entrance occupied
        cls = self.rng.choice(list(CLASS_P), p=list(CLASS_P.values()))
        kmh = float(self.rng.uniform(25, 55))
        col = tuple(int(c) for c in self.rng.integers(20, 235, 3))
        v = _Vehicle(self._next, str(cls), route, 0.0, kmh / 3.6 * PX_PER_M / self.fps, col)
        self._next += 1
        self.vehicles.append(v)
        self.speeds_kmh[v.vid] = kmh

    def _green(self, route: str, frame: int) -> bool:
        ns = (frame // self.phase_len) % 2 == 0
        return ns if route in "NS" else not ns

    def _stop_pos(self, v: _Vehicle) -> float:
        """Distance along the route at which the vehicle's front reaches the stop line."""
        L = SIZES[v.cls][0]
        span = H if v.route in "NS" else W
        return span / 2 - ROAD / 2 - 8 + L / 2

    def frames(self):
        for f in range(self.n_frames):
            for r in "NSEW":
                if self.rng.random() < self.spawn_rate:
                    self._spawn(r, f)
            # move
            for v in sorted(self.vehicles, key=lambda v: -v.pos):
                old_c = v.centre()
                new_pos = v.pos + v.speed
                stop = self._stop_pos(v)
                if not self._green(v.route, f) and v.pos <= stop < new_pos + 1:
                    new_pos = min(new_pos, stop)  # wait at the red light
                ahead = [u for u in self.vehicles if u.route == v.route and u.pos > v.pos]
                if ahead:
                    u = min(ahead, key=lambda u: u.pos)
                    gap = u.pos - SIZES[u.cls][0] - 10
                    new_pos = min(new_pos, max(v.pos, gap))
                v.pos = new_pos
                new_c = v.centre()
                for ln in self.lines:
                    d = ln.crossing(old_c, new_c)
                    if d:
                        self.crossings.append({"frame": f, "vid": v.vid, "line": ln.name,
                                               "direction": d, "label": v.cls})
            self.vehicles = [v for v in self.vehicles if not v.gone()]
            yield self._render(f)

    def _render(self, f: int) -> np.ndarray:
        gain = 1.0 + 0.08 * np.sin(2 * np.pi * f / (self.fps * 40))  # slow lighting drift
        img = np.clip(self.bg.astype(np.float32) * gain, 0, 255)
        if self.shadows and self.vehicles:  # soft shadows offset to the south-east
            sh = np.zeros(img.shape[:2], np.float32)
            for v in self.vehicles:
                x, y, w, h = v.rect()
                cv2.rectangle(sh, (int(x + 5), int(y + 5)), (int(x + w + 5), int(y + h + 5)), 1, -1)
            img *= 1 - 0.35 * cv2.GaussianBlur(sh, (7, 7), 0)[..., None]
        for v in self.vehicles:
            x, y, w, h = v.rect()
            p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(img, p1, p2, v.color, -1)
            # windscreen + roof so the blob isn't uniform
            if v.cls != "motorcycle":
                inset = 3
                cv2.rectangle(img, (p1[0] + inset, p1[1] + inset), (p2[0] - inset, p2[1] - inset),
                              tuple(int(c * 0.7) for c in v.color), 1)
        img += self._noise[int(self.rng.integers(len(self._noise)))]
        return np.clip(img, 0, 255).astype(np.uint8)

    def ground_truth(self) -> dict:
        tallies: dict = defaultdict(int)
        for c in self.crossings:
            tallies[(c["line"], c["direction"], c["label"])] += 1
        by_class: dict = defaultdict(int)
        for (_, _, cls), n in tallies.items():
            by_class[cls] += n
        return {"total": len(self.crossings), "by_class": dict(sorted(by_class.items())),
                "tallies": dict(tallies)}

    def write_video(self, path: str) -> None:
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (W, H))
        for fr in self.frames():
            wr.write(fr)
        wr.release()
