"""Named zones, a fading density heat-map, crowd motion and per-zone alarms for video.

A control room does not watch one number for the whole frame. It watches places:
the gate, the ramp, the platform edge. This module splits the density map into
named polygons and keeps, for each one, its head count, its people per m² and an
alarm with hysteresis, so a zone has to stay over its limit for a few seconds
before the alarm fires and has to drop clearly below it before the alarm clears.

It also keeps two maps over time:

* a *live* heat-map, an exponential moving average of the density, so the overlay
  fades smoothly instead of flickering frame to frame;
* a *dwell* map, the time-averaged density, which shows where people spent the
  most time over the whole clip (the hot spots a planner would redesign).

Crowd motion comes from dense optical flow (Farnebäck), averaged over grid cells
and weighted by the density, so arrows only appear where there are people.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .safety import SafetyConfig, px_per_m_map

CLEAR, WATCH, ALERT = 0, 1, 2
STATE_NAMES = {CLEAR: "CLEAR", WATCH: "WATCH", ALERT: "ALERT"}
STATE_BGR = {CLEAR: (80, 175, 76), WATCH: (0, 176, 255), ALERT: (40, 40, 230)}


@dataclass
class Zone:
    name: str
    polygon: np.ndarray                 # Nx2 pixel coordinates (x, y) in the analysed frame
    limit_ppm2: float | None = None     # alarm on people per m² ...
    limit_people: float | None = None   # ... or on a head count (a capacity)

    def __post_init__(self):
        self.polygon = np.asarray(self.polygon, np.int32).reshape(-1, 2)
        if (self.limit_ppm2 is None) == (self.limit_people is None):
            raise ValueError(f"zone {self.name!r}: give exactly one of limit_ppm2 / limit_people")

    @property
    def unit(self) -> str:
        return "p/m2" if self.limit_ppm2 is not None else "people"

    @property
    def limit(self) -> float:
        return self.limit_ppm2 if self.limit_ppm2 is not None else self.limit_people


def load_zones(path: str | Path, frame_size: tuple[int, int] | None = None) -> list[Zone]:
    """Read zones from JSON. Coordinates may be in pixels of a reference size
    ("size": [w, h]); they are rescaled to `frame_size` (w, h) when given."""
    spec = json.loads(Path(path).read_text())
    ref = spec.get("size")
    zones = []
    for z in spec["zones"]:
        poly = np.asarray(z["polygon"], np.float32)
        if ref and frame_size:
            poly = poly * np.array([frame_size[0] / ref[0], frame_size[1] / ref[1]], np.float32)
        zones.append(Zone(z["name"], np.round(poly), z.get("limit_ppm2"), z.get("limit_people")))
    return zones


def zone_masks(zones: list[Zone], shape: tuple[int, int]) -> list[np.ndarray]:
    masks = []
    for z in zones:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [z.polygon], 1)
        masks.append(m.astype(bool))
    return masks


@dataclass
class ZoneReading:
    count: float        # people inside the polygon
    area_m2: float      # ground area of the polygon with the per-row scale
    ppm2: float         # count / area
    value: float        # the quantity the alarm watches (ppm2 or count)
    fill: float         # value / limit; 1.0 means at the limit


def zone_areas_m2(masks: list[np.ndarray], cfg: SafetyConfig) -> list[float]:
    h, w = masks[0].shape if masks else (0, 0)
    m2_per_px = 1.0 / px_per_m_map(h, w, cfg) ** 2
    return [float(m2_per_px[m].sum()) for m in masks]


def read_zones(density: np.ndarray, zones: list[Zone], masks: list[np.ndarray],
               areas_m2: list[float]) -> list[ZoneReading]:
    out = []
    for z, m, a in zip(zones, masks, areas_m2):
        count = float(density[m].sum())
        ppm2 = count / max(a, 1e-6)
        value = ppm2 if z.limit_ppm2 is not None else count
        out.append(ZoneReading(count, a, ppm2, value, value / z.limit))
    return out


@dataclass
class ZoneAlarm:
    """Alarm with dwell time and hysteresis.

    WATCH as soon as the value reaches `watch_frac` of the limit. ALERT once it has
    stayed at or above the limit for `hold_s` seconds. An ALERT clears only after
    the value has stayed below `clear_frac` of the limit for `hold_s` seconds,
    which stops a zone sitting right at the limit from toggling every frame.
    """
    limit: float
    hold_s: float = 3.0
    watch_frac: float = 0.7
    clear_frac: float = 0.85
    state: int = CLEAR
    _over_since: float | None = None
    _under_since: float | None = None
    events: list = field(default_factory=list)

    def update(self, t: float, value: float) -> int:
        over = value >= self.limit
        if over:
            self._over_since = t if self._over_since is None else self._over_since
        else:
            self._over_since = None
        if value < self.clear_frac * self.limit:
            self._under_since = t if self._under_since is None else self._under_since
        else:
            self._under_since = None

        if self.state == ALERT:
            if self._under_since is not None and t - self._under_since >= self.hold_s:
                self.state = WATCH if value >= self.watch_frac * self.limit else CLEAR
                self.events.append((t, "cleared"))
        elif over and t - self._over_since >= self.hold_s:
            self.state = ALERT
            self.events.append((self._over_since, "alert"))
        else:
            self.state = WATCH if value >= self.watch_frac * self.limit else CLEAR
        return self.state


class HeatMemory:
    """Live heat-map (EMA with a half-life in seconds) and time-averaged dwell map."""

    def __init__(self, half_life_s: float = 1.5):
        self.half_life_s = half_life_s
        self.live: np.ndarray | None = None
        self.dwell_sum: np.ndarray | None = None
        self.total_t = 0.0
        self._t: float | None = None

    def update(self, t: float, density: np.ndarray) -> np.ndarray:
        d = density.astype(np.float32)
        if self.live is None:
            self.live, self.dwell_sum = d.copy(), np.zeros_like(d)
        else:
            dt = max(t - self._t, 1e-6)
            a = 1.0 - 0.5 ** (dt / self.half_life_s)
            self.live += a * (d - self.live)
            self.dwell_sum += d * dt
            self.total_t += dt
        self._t = t
        return self.live

    @property
    def dwell(self) -> np.ndarray:
        """Average density over the clip so far (people per pixel)."""
        return self.dwell_sum / max(self.total_t, 1e-6)


def remove_static(density: np.ndarray, static: np.ndarray | None) -> np.ndarray:
    """Subtract the density the estimator reports on the empty scene.

    With a fixed camera, clutter that looks like heads to the model (signs, cones,
    railings) shows up in every frame. Running the model once on a median
    background image, built from frames spread across the clip so walkers vanish,
    measures that false density; subtracting it, clipped at zero, leaves the
    density that comes and goes with people."""
    if static is None:
        return density
    return np.clip(density - static, 0, None)


def median_background(frames: list[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def crowd_flow(prev_gray: np.ndarray, gray: np.ndarray, density: np.ndarray, cell: int = 48,
               min_people: float = 0.3, min_speed_px: float = 1.0):
    """Mean motion of the crowd per grid cell.

    Returns a list of (x, y, dx, dy, people) with (x, y) the cell centre and
    (dx, dy) the density-weighted mean optical flow in pixels per frame. Cells
    with fewer than `min_people` or slower than `min_speed_px` are dropped."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = gray.shape
    out = []
    for y0 in range(0, h - cell // 2, cell):
        for x0 in range(0, w - cell // 2, cell):
            d = density[y0:y0 + cell, x0:x0 + cell]
            people = float(d.sum())
            if people < min_people:
                continue
            f = flow[y0:y0 + cell, x0:x0 + cell]
            mag = np.linalg.norm(f, axis=2)
            wgt = d * (mag > min_speed_px)  # static background pixels inside the cell do not vote
            if wgt.sum() <= 1e-6:
                continue
            dx = float((f[..., 0] * wgt).sum() / wgt.sum())
            dy = float((f[..., 1] * wgt).sum() / wgt.sum())
            if np.hypot(dx, dy) < min_speed_px:
                continue
            out.append((x0 + d.shape[1] / 2, y0 + d.shape[0] / 2, dx, dy, people))
    return out
