"""Synthetic broadcast-style court photos with known ground truth.

A pinhole camera is placed in the stands looking at the court. The ground
plane (z = 0) maps to the image through H = K [r1 r2 t], so every synthetic
image comes with its exact court->image homography and the true positions of
the "players" painted on it. This lets the whole pipeline be tested and
scored without any self-captured data.
"""
import cv2
import numpy as np

from .render import apply_h, draw_template


def look_at_camera(cam_pos, target, f, img_size):
    w, h = img_size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    fwd = np.asarray(target, float) - np.asarray(cam_pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    t = -R @ np.asarray(cam_pos, float)
    P = K @ np.c_[R, t]
    H = P[:, [0, 1, 3]]
    return P, H / H[2, 2]


def random_camera(template, rng, img_size=(1280, 720), view="full"):
    """Sample a camera like a sideline/stand view. view = 'full' or 'partial'."""
    L, W = template.length, template.width
    for _ in range(2000):
        dist = rng.uniform(6, 18) * template.width / 15
        height = rng.uniform(5, 12)
        cam = np.array([L / 2 + rng.uniform(-0.25, 0.25) * L, -dist, height])
        if view == "full":
            target = [L / 2 + rng.uniform(-2, 2), W / 2 + rng.uniform(-1.5, 1.5), 0]
            f = rng.uniform(550, 900)
        else:
            target = [rng.uniform(0.15, 0.85) * L, W / 2 + rng.uniform(-2, 2), 0]
            f = rng.uniform(700, 1400)
        P, H = look_at_camera(cam, target, f, img_size)
        c = apply_h(H, template.corners())
        w, h = img_size
        inside = (c[:, 0] > 0) & (c[:, 0] < w) & (c[:, 1] > 0) & (c[:, 1] < h)
        if view == "full" and inside.all():
            return P, H
        if view == "partial" and 1 <= inside.sum() <= 3:
            return P, H
    raise RuntimeError("could not sample a valid camera")


def _stands_background(rng, size):
    w, h = size
    bg = np.zeros((h, w, 3), np.float32)
    bg[:] = rng.uniform(20, 60, 3)
    for _ in range(1500):  # crowd-ish speckle
        x, y = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(2, 7))
        cv2.circle(bg, (int(x), int(y)), r, rng.uniform(0, 255, 3).tolist(), -1)
    return cv2.GaussianBlur(bg, (0, 0), 1.5)


def render_background(template, H, rng, img_size=(1280, 720)):
    """Floor (wood texture + markings) seen through H, over a crowd background.

    Returned as float32 so callers can keep compositing before quantising.
    """
    margin = 4.0
    ppm = 40
    canvas, S = draw_template(template, ppm=ppm, margin=margin, line_px=3,
                              bg=tuple(int(v * 0.8) for v in template.floor_bgr))
    # wood-ish texture on the floor
    ch, cw = canvas.shape[:2]
    planks = rng.normal(0, 5, (ch // 4 + 1, cw // 60 + 1)).astype(np.float32)
    tex = cv2.resize(planks, (cw, ch), interpolation=cv2.INTER_NEAREST)[..., None]
    canvas = np.clip(canvas.astype(np.float32) + tex, 0, 255).astype(np.uint8)
    M = H @ np.linalg.inv(S)
    floor = cv2.warpPerspective(canvas, M, img_size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(canvas.shape[:2], 255, np.uint8), M, img_size)
    img = _stands_background(rng, img_size)
    m = (mask[..., None] / 255.0).astype(np.float32)
    img = img * (1 - m) + floor.astype(np.float32) * m
    return img


def render_scene(template, seed=0, img_size=(1280, 720), view="full",
                 n_players=8, noise=6.0):
    """Return (image_bgr, H_true, players) where players is a list of dicts
    with 'court_xy' (metres), 'foot_px' (pixels) and 'team'."""
    rng = np.random.default_rng(seed)
    P, H = random_camera(template, rng, img_size, view)
    w, h = img_size
    img = render_background(template, H, rng, img_size)

    # players: coloured ellipses standing on the floor
    teams = [rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)]
    players = []
    for i in range(n_players):
        xy = np.array([rng.uniform(1, template.length - 1), rng.uniform(1, template.width - 1)])
        foot = apply_h(H, xy)[0]
        head = P @ np.array([xy[0], xy[1], 1.9, 1.0])
        head = head[:2] / head[2]
        hgt = np.linalg.norm(head - foot)
        if not (0 <= foot[0] < w and 0 <= foot[1] < h) or hgt < 3:
            continue
        centre = tuple(int(v) for v in (foot + head) / 2)
        team = i % 2
        cv2.ellipse(img, centre, (max(2, int(hgt * 0.18)), int(hgt / 2)), 0, 0, 360,
                    teams[team].tolist(), -1, cv2.LINE_AA)
        players.append({"court_xy": xy, "foot_px": foot, "team": team})
    # ball on the floor
    ball = np.array([rng.uniform(2, template.length - 2), rng.uniform(2, template.width - 2)])
    bpx = apply_h(H, ball)[0]
    rad = max(2, int(0.12 * np.linalg.norm(apply_h(H, ball + [0.24, 0])[0] - bpx) / 0.24 * 1.0))
    cv2.circle(img, tuple(int(v) for v in bpx), rad, (0, 110, 240), -1, cv2.LINE_AA)
    players.append({"court_xy": ball, "foot_px": bpx, "team": "ball"})

    # lighting gradient + sensor noise + slight blur
    gx = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.9, 1.15), w, dtype=np.float32)
    img *= gx[None, :, None]
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return np.clip(img, 0, 255).astype(np.uint8), H, players
