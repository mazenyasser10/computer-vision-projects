"""Synthetic basketball possession: ten players and a ball moving on the court,
filmed by a fixed camera in the stands.

The motion is scripted but plausible: the attacking team brings the ball up
from the back court, settles into a 5-out / 4-out-1-in spacing around the
right basket, off-ball players cut to the rim and refill empty spots, the
ball is passed around, and the possession ends with a shot. Each defender
shadows their man from the basket side. Every frame comes with ground truth
(court positions, ball, holder, pass events), so the tracker and the
heatmaps built from it can be scored in metres.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .render import apply_h
from .synth import look_at_camera, render_background

TEAM_BGR = [(45, 45, 205), (205, 110, 35)]  # attack (red), defence (blue)
BALL_BGR = (0, 120, 245)


@dataclass
class Play:
    template: object
    fps: float
    P: np.ndarray  # 3x4 camera matrix (metres -> px)
    H: np.ndarray  # court plane -> px
    pos: np.ndarray  # (T, 10, 2) court metres; players 0-4 attack, 5-9 defend
    ball: np.ndarray  # (T, 3) metres, z = height
    holder: np.ndarray  # (T,) player index holding the ball, -1 in flight
    passes: list = field(default_factory=list)  # dicts: t_release, t_catch, passer, receiver
    team: np.ndarray = field(default_factory=lambda: np.repeat([0, 1], 5))

    @property
    def n_frames(self):
        return len(self.pos)


def _spots(template):
    L, W = template.length, template.width
    bx, by = L - 1.575, W / 2
    return np.array([
        [bx - 7.6, by],          # top
        [bx - 6.0, by - 4.9],    # left wing
        [bx - 6.0, by + 4.9],    # right wing
        [bx - 0.9, by - 6.6],    # left corner
        [bx - 0.9, by + 6.6],    # right corner
        [bx - 1.6, by + 2.3],    # right block
        [bx - 5.6, by - 2.5],    # left elbow
    ]), np.array([bx, by])


def _step(p, v, target, vmax, dt, accel=7.0):
    """Move towards a target with a speed and acceleration limit."""
    d = target - p
    dist = np.linalg.norm(d)
    want = d / dist * min(vmax, 1.6 * dist) if dist > 1e-6 else np.zeros(2)
    dv = want - v
    n = np.linalg.norm(dv)
    if n > accel * dt:
        dv *= accel * dt / n
    v = v + dv
    return p + v * dt, v


def simulate_play(template, seed=0, seconds=20.0, fps=10.0, img_size=(1280, 720)):
    """Generate the ground-truth motion of one possession and its camera."""
    rng = np.random.default_rng(seed)
    L, W = template.length, template.width
    dt = 1.0 / fps
    T = int(round(seconds * fps))
    spots, basket = _spots(template)

    # camera on the near side line, high in the stands, framing the whole court
    cam = np.array([L / 2 + rng.uniform(-1.5, 1.5), -rng.uniform(13, 15), rng.uniform(10, 12)])
    tgt = [L / 2 + rng.uniform(-1, 1), W / 2 + rng.uniform(-0.5, 0.5), 0]
    f = 1800.0
    P, H = look_at_camera(cam, tgt, f, img_size)
    for _ in range(80):  # largest zoom that keeps the full court is in frame
        c = apply_h(H, template.corners())
        if (c[:, 0].min() > 8 and c[:, 0].max() < img_size[0] - 8
                and c[:, 1].min() > 8 and c[:, 1].max() < img_size[1] - 8):
            break
        f *= 0.97
        P, H = look_at_camera(cam, tgt, f, img_size)

    p = np.zeros((10, 2))
    v = np.zeros((10, 2))
    lanes = np.array([W / 2, 2.0, W - 2.0, 3.5, W - 3.5])
    p[:5, 0] = rng.uniform(3.0, 7.5, 5)
    p[:5, 1] = lanes + rng.normal(0, 0.6, 5)
    p[0] = [6.0, W / 2 + rng.normal(0, 0.8)]  # point guard brings it up
    assign = np.array([0, 1, 2, 3, 6])  # attacker -> spot index
    rng.shuffle(assign[1:])
    p[5:] = p[:5] + [3.0, 0] + rng.normal(0, 0.5, (5, 2))

    # nobody stands still: each attacker sways around their spot (jab steps,
    # relocating along the arc), so the clip shows realistic spread
    drift_amp = rng.uniform(0.8, 1.4, (5, 1))
    drift_T = rng.uniform(2.5, 4.5, (5, 2))
    drift_ph = rng.uniform(0, 2 * np.pi, (5, 2))
    holder = 0
    flight = None  # (t0, t1, from_xy3, to_xy3, receiver)
    next_pass = rng.uniform(4.5, 5.5)
    next_cut = rng.uniform(5.0, 6.5)
    cutter = None  # (player, phase, until)
    shot_t = seconds - 1.4
    shot = None

    pos = np.zeros((T, 10, 2))
    ball = np.zeros((T, 3))
    hold = np.full(T, -1)
    passes = []

    for k in range(T):
        t = k * dt
        # --- attack: spots, cuts and refills
        targets = spots[assign] + drift_amp * np.stack(
            [np.sin(2 * np.pi * t / drift_T[:, 0] + drift_ph[:, 0]),
             np.sin(2 * np.pi * t / drift_T[:, 1] + drift_ph[:, 1])], 1)
        if t < 3.0:  # transition: run up the floor in lanes
            targets[:, 0] = np.minimum(targets[:, 0], p[:5, 0] + 6)
        if cutter is None and t >= next_cut and t < shot_t - 2:
            cand = [i for i in range(5) if i != holder and (flight is None or i != flight[3])]
            cutter = (int(rng.choice(cand)), "in", t + 1.6, rng.choice([-0.8, 0.8]))
        if cutter is not None:
            i, phase, until, side = cutter
            if phase == "in":
                targets[i] = basket + [-1.0, side]
                if t >= until:
                    free = [s for s in range(len(spots)) if s not in assign]
                    assign[i] = int(rng.choice(free))
                    cutter = (i, "out", t + 1.8, side)
            elif t >= until:
                cutter = None
                next_cut = t + rng.uniform(0.8, 2.0)
        vmax = np.full(5, 6.0 if t < 3.5 else 3.2)
        if cutter is not None:
            vmax[cutter[0]] = 5.5
        jitter = rng.normal(0, 0.15, (5, 2))
        for i in range(5):
            p[i], v[i] = _step(p[i], v[i], targets[i] + jitter[i], vmax[i], dt)

        # --- defence: between man and basket, sagging off away from the ball
        bxy = p[holder] if flight is None else p[flight[3]]
        for j in range(5):
            m = p[j]
            toward = basket - m
            toward /= max(np.linalg.norm(toward), 1e-6)
            sag = 1.0 + 0.12 * np.linalg.norm(m - bxy)
            tgt_d = m + toward * min(sag, 2.6)
            p[5 + j], v[5 + j] = _step(p[5 + j], v[5 + j], tgt_d, 6.5, dt, accel=9.0)
        p[:, 0] = np.clip(p[:, 0], 0.4, L - 0.4)
        p[:, 1] = np.clip(p[:, 1], 0.4, W - 0.4)

        # --- ball: dribble, pass, shot
        if shot is not None:
            t0, t1, a, b = shot
            u = min(1.0, (t - t0) / (t1 - t0))
            xy = a[:2] + u * (b[:2] - a[:2])
            z = a[2] + u * (b[2] - a[2]) + 2.2 * 4 * u * (1 - u)
            ball[k] = [xy[0], xy[1], z]
        elif flight is not None:
            t0, t1, a, r, passer = flight
            b = np.r_[p[r] + [0.3, 0.0], 1.2]
            u = min(1.0, (t - t0) / (t1 - t0))
            xy = a[:2] + u * (b[:2] - a[:2])
            z = a[2] + u * (b[2] - a[2]) + 0.6 * 4 * u * (1 - u)
            ball[k] = [xy[0], xy[1], z]
            if u >= 1.0:
                passes.append({"t_release": t0, "t_catch": t, "passer": passer,
                               "receiver": r})
                holder, flight = r, None
                next_pass = t + rng.uniform(1.0, 2.4)
        if flight is None and shot is None:
            hand = p[holder] + [0.3, 0.0]
            dribble = 0.25 + 0.75 * abs(np.sin(np.pi * t * 2.2))
            ball[k] = [hand[0], hand[1], dribble if v[holder] @ v[holder] > 0.3 else 1.1]
            hold[k] = holder
            if t >= shot_t:
                shot = (t, t + 1.1, np.r_[hand, 2.2], np.r_[basket, 3.05])
            elif t >= next_pass and t > 3.5:
                cand = [i for i in range(5) if i != holder
                        and np.linalg.norm(p[i] - p[holder]) < 10.0
                        and (cutter is None or cutter[0] != i or cutter[1] == "out")]
                if cand:
                    r = int(rng.choice(cand))
                    a = np.r_[hand, 1.3]
                    dur = max(0.35, np.linalg.norm(p[r] - p[holder]) / 10.0)
                    flight = (t, t + dur, a, r, holder)
                    hold[k] = -1
        pos[k] = p
    return Play(template, fps, P, H, pos, ball, hold, passes)


def render_frames(play, seed=0, img_size=(1280, 720), noise=5.0):
    """Yield BGR frames of the play as seen by its camera."""
    rng = np.random.default_rng(seed + 1)
    bg = np.clip(render_background(play.template, play.H, rng, img_size), 0, 255)
    gx = np.linspace(rng.uniform(0.8, 0.95), rng.uniform(1.0, 1.1), img_size[0], dtype=np.float32)
    bg = np.clip(bg * gx[None, :, None], 0, 255).astype(np.uint8)
    w, h = img_size
    noises = [rng.normal(0, noise, (h, w, 3)).astype(np.int16) for _ in range(6)]
    shade = rng.uniform(-18, 18, 10)  # slight per-player kit/skin variation

    def proj(x, y, z):
        q = play.P @ np.array([x, y, z, 1.0])
        return q[:2] / q[2], q[2]

    for k in range(play.n_frames):
        img = bg.copy()
        items = []
        for i in range(10):
            x, y = play.pos[k, i]
            foot, depth = proj(x, y, 0)
            head, _ = proj(x, y, 1.95)
            items.append((depth, "p", i, foot, head))
        bx, by, bz = play.ball[k]
        bpx, bdepth = proj(bx, by, bz)
        items.append((bdepth - 0.4, "b", -1, bpx, None))  # ball just in front of the holder
        for depth, kind, i, a, b in sorted(items, key=lambda it: -it[0]):
            if kind == "p":
                hgt = np.linalg.norm(b - a)
                c = np.clip(np.array(TEAM_BGR[i // 5]) + shade[i], 0, 255).tolist()
                centre = tuple(int(round(u)) for u in (a + b) / 2 + [0, hgt * 0.06])
                cv2.ellipse(img, centre, (max(2, int(hgt * 0.17)), int(hgt * 0.44)), 0, 0, 360,
                            c, -1, cv2.LINE_AA)
                hc = tuple(int(round(u)) for u in b + [0, hgt * 0.06])
                cv2.circle(img, hc, max(2, int(hgt * 0.07)), (70, 95, 140), -1, cv2.LINE_AA)
            else:
                r = max(2, int(round(0.12 * play.P[0, 0] / depth)))
                cv2.circle(img, tuple(int(round(u)) for u in a), r, BALL_BGR, -1, cv2.LINE_AA)
        img = np.clip(img.astype(np.int16) + noises[k % len(noises)], 0, 255).astype(np.uint8)
        yield cv2.GaussianBlur(img, (0, 0), 0.7)
