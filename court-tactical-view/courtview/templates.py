"""Metric court templates.

All coordinates are in metres, origin at one corner of the court, x along the
long axis (length) and y along the short axis (width).

Each template stores:
  * ``segments``: straight line markings as ((x1, y1), (x2, y2)).
  * ``arcs``: circular markings as (cx, cy, r, start_deg, end_deg).
  * ``long_lines`` / ``short_lines``: the infinite straight lines used to form
    homography hypotheses, parallel to the x axis (y = c) and the y axis
    (x = c) respectively. Only lines that are long and reliably visible are
    listed here, so the search stays small.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CourtTemplate:
    name: str
    length: float
    width: float
    segments: list
    arcs: list
    long_lines: list  # y = c
    short_lines: list  # x = c
    floor_bgr: tuple = (60, 130, 200)
    paint_bgr: tuple | None = None
    paint_polys: list = field(default_factory=list)

    def sample_points(self, step=0.15):
        """Dense points (N, 2) along every marking, used to score a homography."""
        pts = []
        for (x1, y1), (x2, y2) in self.segments:
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step) + 1)
            t = np.linspace(0, 1, n)
            pts.append(np.stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], 1))
        for cx, cy, r, a0, a1 in self.arcs:
            n = max(4, int(np.deg2rad(abs(a1 - a0)) * r / step) + 1)
            a = np.deg2rad(np.linspace(a0, a1, n))
            pts.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))
        return np.concatenate(pts).astype(np.float64)

    def polylines(self, step=0.05):
        """Markings as a list of (N, 2) polylines in metres, for drawing."""
        out = [np.array(s, dtype=np.float64) for s in self.segments]
        for cx, cy, r, a0, a1 in self.arcs:
            n = max(8, int(np.deg2rad(abs(a1 - a0)) * r / step) + 1)
            a = np.deg2rad(np.linspace(a0, a1, n))
            out.append(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))
        return out

    def corners(self):
        L, W = self.length, self.width
        return np.array([[0, 0], [L, 0], [L, W], [0, W]], dtype=np.float64)

    def symmetries(self):
        """3x3 matrices of the court's mirror symmetries (identity included)."""
        L, W = self.length, self.width
        fx = np.array([[-1, 0, L], [0, 1, 0], [0, 0, 1]], float)
        fy = np.array([[1, 0, 0], [0, -1, W], [0, 0, 1]], float)
        return [np.eye(3), fx, fy, fx @ fy]


def basketball_fiba(L=28.0, W=15.0, lane_half=2.45, ft=5.8, basket=1.575, r3=6.75,
                    c3=0.9, circle=1.8, name="basketball"):
    """FIBA basketball court, 28 m x 15 m (2010+ markings, simplified).

    The keyword arguments let the same drawing code produce other rule sets
    (see basketball_nba)."""
    cy = W / 2
    # x where the arc meets the straight part: basket + sqrt(r3^2 - (cy-c3)^2)
    x3 = basket + np.sqrt(r3**2 - (cy - c3) ** 2)
    a3 = np.rad2deg(np.arcsin((cy - c3) / r3))

    segs = [
        ((0, 0), (L, 0)), ((0, W), (L, W)),  # sidelines
        ((0, 0), (0, W)), ((L, 0), (L, W)),  # baselines
        ((L / 2, 0), (L / 2, W)),  # centre line
    ]
    arcs = [(L / 2, cy, circle, 0, 360)]
    for side in (0, 1):
        def X(x):
            return x if side == 0 else L - x
        segs += [
            ((X(0), cy - lane_half), (X(ft), cy - lane_half)),
            ((X(0), cy + lane_half), (X(ft), cy + lane_half)),
            ((X(ft), cy - lane_half), (X(ft), cy + lane_half)),
            ((X(0), c3), (X(x3), c3)),
            ((X(0), W - c3), (X(x3), W - c3)),
        ]
        if side == 0:
            arcs += [(ft, cy, circle, -90, 90), (basket, cy, r3, -a3, a3)]
        else:
            arcs += [(L - ft, cy, circle, 90, 270), (L - basket, cy, r3, 180 - a3, 180 + a3)]
    paint = []
    for side in (0, 1):
        xs = (0, ft) if side == 0 else (L - ft, L)
        paint.append(np.array([[xs[0], cy - lane_half], [xs[1], cy - lane_half],
                               [xs[1], cy + lane_half], [xs[0], cy + lane_half]]))
    return CourtTemplate(
        name=name, length=L, width=W, segments=segs, arcs=arcs,
        long_lines=[0.0, cy - lane_half, cy + lane_half, W],
        short_lines=[0.0, ft, L / 2, L - ft, L],
        floor_bgr=(70, 140, 205), paint_bgr=(40, 70, 160), paint_polys=paint,
    )


def basketball_nba():
    """NBA court, 94 ft x 50 ft (28.65 m x 15.24 m), 16 ft lane, 23 ft 9 in arc."""
    return basketball_fiba(L=28.65, W=15.24, lane_half=2.44, ft=5.79, basket=1.6,
                           r3=7.24, c3=0.91, circle=1.83, name="nba")


def futsal():
    """Futsal court, 40 m x 20 m (FIFA futsal laws, simplified)."""
    L, W = 40.0, 20.0
    cy = W / 2
    r = 6.0  # penalty area quarter-circle radius
    half_seg = 3.16 / 2  # straight part of the penalty area line
    segs = [
        ((0, 0), (L, 0)), ((0, W), (L, W)),
        ((0, 0), (0, W)), ((L, 0), (L, W)),
        ((L / 2, 0), (L / 2, W)),
        ((r, cy - half_seg), (r, cy + half_seg)),
        ((L - r, cy - half_seg), (L - r, cy + half_seg)),
    ]
    arcs = [
        (L / 2, cy, 3.0, 0, 360),
        (0, cy - half_seg, r, -90, 0), (0, cy + half_seg, r, 0, 90),
        (L, cy - half_seg, r, 180, 270), (L, cy + half_seg, r, 90, 180),
    ]
    return CourtTemplate(
        name="futsal", length=L, width=W, segments=segs, arcs=arcs,
        long_lines=[0.0, W],
        short_lines=[0.0, r, L / 2, L - r, L],
        floor_bgr=(90, 120, 60),
    )


TEMPLATES = {"basketball": basketball_fiba, "nba": basketball_nba, "futsal": futsal}


def get_template(name):
    try:
        return TEMPLATES[name]()
    except KeyError:
        raise ValueError(f"unknown court '{name}', choose from {sorted(TEMPLATES)}")
