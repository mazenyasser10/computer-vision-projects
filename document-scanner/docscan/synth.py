"""Synthetic 'phone photos' of documents and ID cards with known corners.

Used to test and benchmark the pipeline before real photos exist. Each sample
is a flat page rendered with text, warped by a random perspective onto a
random background, then degraded with uneven lighting, a shadow, blur, noise
and JPEG compression. Ground-truth corners are saved alongside.

All card content is fake (random words, placeholder photo box).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

WORDS = ("computer vision homography perspective warp canny edge contour corner "
         "threshold adaptive scan page document lecture notes cairo university "
         "student week exam image pixel kernel filter gradient matrix camera").split()
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]


def _sentence(rng, n):
    return " ".join(rng.choice(WORDS, n))


def render_page(rng, w=840, h=1188) -> np.ndarray:
    """An A4-ratio page with a heading, paragraphs, and sometimes a table."""
    paper = np.array([rng.integers(235, 256)] * 3, dtype=np.uint8)
    paper[rng.integers(3)] -= rng.integers(0, 12)  # slight tint
    page = np.full((h, w, 3), paper, np.uint8)
    font = FONTS[rng.integers(len(FONTS))]
    y = 90
    cv2.putText(page, _sentence(rng, 3).title(), (60, y), font, 1.3, (20, 20, 20), 3, cv2.LINE_AA)
    y += 60
    while y < h - 80:
        if rng.random() < 0.08:  # a small table
            rows, cols = rng.integers(3, 6), rng.integers(2, 5)
            th = rows * 36
            if y + th > h - 80:
                break
            for r in range(rows + 1):
                cv2.line(page, (60, y + r * 36), (w - 60, y + r * 36), (40, 40, 40), 1)
            for c in range(cols + 1):
                x = 60 + c * (w - 120) // cols
                cv2.line(page, (x, y), (x, y + th), (40, 40, 40), 1)
            y += th + 40
            continue
        line = _sentence(rng, rng.integers(5, 9))
        cv2.putText(page, line, (60, y), font, 0.75, (30, 30, 30), 1 + int(rng.random() < 0.5), cv2.LINE_AA)
        y += 34 + (24 if rng.random() < 0.15 else 0)
    return page


def render_id_card(rng, w=856, h=540) -> np.ndarray:
    """An ID-1 (85.6 x 54 mm) style card with a header band, photo box and fields."""
    base = rng.integers(190, 250, 3).astype(np.uint8)
    card = np.full((h, w, 3), base, np.uint8)
    # soft guilloche-like background pattern
    xs = np.arange(w)
    for k in range(0, h, 18):
        ys = (k + 8 * np.sin(xs / 30 + k)).astype(int)
        pts = np.c_[xs, ys].reshape(-1, 1, 2)
        cv2.polylines(card, [pts], False, (base * 0.92).tolist(), 1, cv2.LINE_AA)
    band = rng.integers(30, 160, 3).tolist()
    cv2.rectangle(card, (0, 0), (w, 110), band, -1)
    cv2.putText(card, "SAMPLE STUDENT CARD", (40, 72), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
    # photo placeholder
    cv2.rectangle(card, (40, 150), (250, 420), (150, 150, 150), -1)
    cv2.circle(card, (145, 240), 50, (110, 110, 110), -1)
    cv2.ellipse(card, (145, 400), (90, 80), 0, 180, 360, (110, 110, 110), -1)
    labels = ["NAME", "ID NO", "FACULTY", "VALID"]
    for i, lab in enumerate(labels):
        yy = 180 + i * 62
        cv2.putText(card, lab, (290, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 70, 70), 1, cv2.LINE_AA)
        val = _sentence(rng, 2).upper() if i != 1 else "".join(map(str, rng.integers(0, 10, 10)))
        cv2.putText(card, val, (290, yy + 30), cv2.FONT_HERSHEY_DUPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    # rounded corners: cards are cut with ~3 mm radius
    r = 30
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (w - r, h - r), (r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    card[mask == 0] = 0
    return card, mask


def render_background(rng, w, h) -> np.ndarray:
    kind = rng.choice(["wood", "solid", "clutter", "fabric"])
    col = rng.integers(40, 200, 3).astype(np.float32)
    if kind == "wood":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        stripes = np.sin(yy / rng.uniform(6, 20) + 3 * np.sin(xx / rng.uniform(80, 200)))
        bg = col[None, None] * (0.85 + 0.15 * stripes[..., None])
    elif kind == "fabric":
        noise = rng.normal(0, 1, (h // 4, w // 4)).astype(np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = col[None, None] * (1 + 0.08 * noise[..., None])
    else:
        bg = np.broadcast_to(col, (h, w, 3)).copy()
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    if kind == "clutter":  # pens, other papers, cables: distractor edges for the detector
        for _ in range(rng.integers(3, 8)):
            c = rng.integers(0, 255, 3).tolist()
            p1 = rng.integers(0, [w, h])
            p2 = p1 + rng.integers(-300, 300, 2)
            if rng.random() < 0.5:
                cv2.line(bg, tuple(map(int, p1)), tuple(map(int, p2)), c, int(rng.integers(3, 12)))
            else:
                cv2.rectangle(bg, tuple(map(int, p1)), tuple(map(int, p2)), c, -1)
    return cv2.add(bg, rng.normal(0, 4, bg.shape).clip(-12, 12).astype(np.int8), dtype=cv2.CV_8U)


def _rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def random_quad(rng, sw, sh, W, H, fill=(0.45, 0.85), max_tilt=30):
    """Image corners of a sw x sh rectangle seen by a pinhole phone camera.

    The page is rotated in-plane (+-25 deg) and tilted toward the camera (up to
    max_tilt deg around x and y), then projected with a focal length typical of
    phone main cameras (~0.8-1.2 x image width) and principal point at the
    image centre. Being a real camera projection, the corners are consistent
    with the aspect-ratio estimator in geometry.estimate_aspect.
    """
    f = rng.uniform(0.8, 1.2) * max(W, H)
    R = _rot(*np.deg2rad([rng.uniform(-max_tilt, max_tilt), rng.uniform(-max_tilt, max_tilt),
                          rng.uniform(-25, 25)]))
    obj = np.array([[-sw / 2, -sh / 2, 0], [sw / 2, -sh / 2, 0], [sw / 2, sh / 2, 0], [-sw / 2, sh / 2, 0]])
    target = rng.uniform(*fill)
    Z = f * max(sw, sh) / (target * min(W, H))  # rough distance for the wanted size
    for _ in range(30):
        P = obj @ R.T + [0, 0, Z]
        q = P[:, :2] / P[:, 2:] * f
        span = q.max(axis=0) - q.min(axis=0)
        k = max(span[0] / (W - 10), span[1] / (H - 10))
        if k <= 1:
            break
        Z *= k * 1.02
    q -= (q.max(axis=0) + q.min(axis=0)) / 2
    lo, hi = q.min(axis=0), q.max(axis=0)
    centre = np.array([rng.uniform(-lo[0] + 5, W - hi[0] - 5), rng.uniform(-lo[1] + 5, H - hi[1] - 5)])
    # Shifting in the image = small camera pan; keep the true centre for aspect estimation
    # by applying the shift as a translation of the object instead.
    shift = centre - [W / 2, H / 2]
    P = obj @ R.T + [0, 0, Z]
    P[:, :2] += shift[None] * Z / f
    q = P[:, :2] / P[:, 2:] * f + [W / 2, H / 2]
    return q.astype(np.float32)


def make_sample(rng, kind="page", W=1200, H=900):
    """Return (photo, flat_truth, corners_TL_TR_BR_BL)."""
    if kind == "id":
        flat, mask = render_id_card(rng)
    else:
        flat = render_page(rng)
        mask = np.full(flat.shape[:2], 255, np.uint8)
    sh, sw = flat.shape[:2]
    if rng.random() < 0.5 and kind == "page":  # landscape framing of a portrait page
        W, H = H, W
    dst = random_quad(rng, sw, sh, W, H)
    src = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = render_background(rng, W, H)
    warped = cv2.warpPerspective(flat, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    # soft drop shadow under the paper
    sh_mask = cv2.GaussianBlur(m, (0, 0), 6)[..., None] if m.ndim == 2 else cv2.GaussianBlur(m[..., 0], (0, 0), 6)[..., None]
    sh_mask = np.roll(sh_mask, (6, 6), axis=(0, 1))
    img = bg.astype(np.float32) * (1 - 0.35 * sh_mask)
    img = img * (1 - m) + warped.astype(np.float32) * m

    # uneven lighting: linear gradient + a soft shadow blob (e.g. the phone/hand)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = rng.uniform(-1, 1, 2)
    light = 1 + 0.25 * (g[0] * (xx / W - 0.5) + g[1] * (yy / H - 0.5))
    if rng.random() < 0.6:
        c = rng.uniform([0, 0], [W, H])
        rad = rng.uniform(0.15, 0.35) * max(W, H)
        light *= 1 - rng.uniform(0.2, 0.45) * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * rad ** 2))
    img *= light[..., None]

    # a thumb holding the card over one corner (only for some ID cards)
    if kind == "id" and rng.random() < 0.35:
        k = rng.integers(4)
        cx, cy = dst[k] + (dst[k] - dst.mean(axis=0)) * -0.05
        skin = np.array([110, 140, 200], np.float32) * rng.uniform(0.7, 1.1)
        thumb = np.zeros((H, W), np.uint8)
        cv2.ellipse(thumb, (int(cx), int(cy)), (int(rng.uniform(45, 70)), int(rng.uniform(80, 110))),
                    float(rng.uniform(0, 180)), 0, 360, 255, -1)
        t = cv2.GaussianBlur(thumb, (0, 0), 3).astype(np.float32)[..., None] / 255
        img = img * (1 - t) + skin * t

    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    img = cv2.add(img, rng.normal(0, 3, img.shape).astype(np.int8), dtype=cv2.CV_8U)
    q = int(rng.integers(60, 95))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return img, flat, dst


def generate(out_dir: str | Path, n: int = 40, seed: int = 0, id_frac: float = 0.3) -> Path:
    """Write n samples to out_dir/images/*.jpg + out_dir/truth/*.png + labels.json."""
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    labels = {}
    for i in range(n):
        kind = "id" if rng.random() < id_frac else "page"
        img, flat, corners = make_sample(rng, kind)
        name = f"synth_{i:03d}_{kind}.jpg"
        cv2.imwrite(str(out / "images" / name), img)
        cv2.imwrite(str(out / "truth" / name.replace(".jpg", ".png")), flat)
        labels[name] = {"kind": kind, "corners": corners.round(2).tolist()}
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    return out
