"""Synthetic test data: fake pilgrim ID cards / luggage tags photographed in harsh sun.

Every sample comes with ground truth (true corners + the exact printed text), so the
pipeline can be scored before any real photos exist. All names and numbers are
randomly generated and fictional; the card design is generic and does not copy any
real issuer's layout.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIRST = ["AHMED", "FATIMA", "OMAR", "AISHA", "YUSUF", "MARYAM", "IBRAHIM", "KHADIJA",
         "HASSAN", "ZAINAB", "MAHMOUD", "SARA", "KHALID", "NOUR", "TARIQ", "LAILA"]
LAST = ["HASSAN", "ABDELRAHMAN", "MANSOUR", "SALEH", "FAROUK", "ELSAYED",
        "KAMAL", "NASSER", "HAMDY", "YOUSSEF", "RASHED", "SHERIF"]
NATION = ["EGYPT", "INDONESIA", "PAKISTAN", "NIGERIA", "TURKEY", "MALAYSIA", "MOROCCO", "JORDAN"]
HOTEL = ["AL NOOR TOWER", "SAFA PLAZA", "ZAMZAM VIEW", "MARWA HOTEL", "HIJRA SUITES"]

_FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
              "/Library/Fonts", "C:/Windows/Fonts"]
_FONT_FILES = {"regular": ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf", "arial.ttf"],
               "bold": ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"]}


def _font(size: int, bold: bool = False):
    for d in _FONT_DIRS:
        for f in _FONT_FILES["bold" if bold else "regular"]:
            p = os.path.join(d, f)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)  # Pillow >= 10.1


@dataclass
class Sample:
    image: np.ndarray        # BGR scene photo
    corners: np.ndarray      # (4,2) TL, TR, BR, BL of the card in the scene
    text: str                # ground-truth text, one line per field
    kind: str                # "id" or "tag"
    card: np.ndarray         # clean flat card (BGR), useful as an upper bound for OCR


def _digits(rng, n):
    return "".join(str(d) for d in rng.integers(0, 10, n))


def make_card(kind: str, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Render a flat card and return (BGR image, ground-truth text)."""
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if kind == "id":
        W, H = 1012, 638                      # ID-1 aspect at ~300 dpi
        header = "PILGRIM ID CARD"
        lines = [f"NAME: {name}",
                 f"PASSPORT: {chr(65 + rng.integers(26))}{_digits(rng, 8)}",
                 f"NATIONALITY: {rng.choice(NATION)}",
                 f"GROUP: G-{_digits(rng, 4)}",
                 f"CAMP: {rng.integers(1, 99)}/{chr(65 + rng.integers(6))}"]
    else:
        W, H = 900, 520
        header = "LUGGAGE TAG"
        lines = [f"NAME: {name}",
                 f"GROUP: G-{_digits(rng, 4)}",
                 f"HOTEL: {rng.choice(HOTEL)}",
                 f"FLIGHT: {''.join(chr(65 + x) for x in rng.integers(0, 26, 2))}{_digits(rng, 3)}",
                 f"TEL: +{_digits(rng, 3)} {_digits(rng, 9)}"]

    paper = tuple(int(v) for v in rng.integers(232, 252, 3))
    band = [(20, 90, 60), (30, 60, 130), (120, 40, 40), (180, 120, 20)][rng.integers(4)]
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, int(H * 0.18)], fill=band)
    d.text((int(W * 0.05), int(H * 0.035)), header, font=_font(int(H * 0.09), True), fill=(255, 255, 255))
    if kind == "tag":
        r = int(H * 0.06)
        cx, cy = int(W * 0.93), int(H * 0.09)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=paper, outline=(90, 90, 90), width=3)
    x0 = int(W * (0.32 if kind == "id" else 0.05))
    y = int(H * 0.25)
    f = _font(int(H * 0.065))
    for ln in lines:
        d.text((x0, y), ln, font=f, fill=(25, 25, 30))
        y += int(H * 0.13)
    if kind == "id":  # grey photo placeholder
        d.rectangle([int(W * 0.04), int(H * 0.26), int(W * 0.27), int(H * 0.86)], fill=(170, 175, 180))
        d.ellipse([int(W * 0.09), int(H * 0.32), int(W * 0.22), int(H * 0.55)], fill=(120, 125, 130))
        d.rectangle([int(W * 0.07), int(H * 0.58), int(W * 0.24), int(H * 0.86)], fill=(120, 125, 130))
    d.rectangle([0, 0, W - 1, H - 1], outline=(150, 150, 150), width=2)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), "\n".join([header] + lines)


def _background(h, w, rng):
    # Muted ground colours (asphalt, sand, marble, fabric): low-frequency blotches plus grain.
    grey = rng.uniform(40, 150)
    base = grey + rng.normal(0, 15, 3).astype(np.float32)
    noise = cv2.resize(rng.normal(0, 18, (h // 64 + 2, w // 64 + 2)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)[..., None]
    fine = cv2.GaussianBlur(rng.normal(0, 10, (h, w)).astype(np.float32), (0, 0), 1.2)[..., None] + \
        rng.normal(0, 3, (h, w, 3)).astype(np.float32)
    return np.clip(base + noise + fine, 0, 255)


def _harsh_light(h, w, rng, strength: float):
    """Per-pixel BGR gain map: warm sun gradient + bluish hard shadow + specular hotspot."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    g = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    g = (g - g.min()) / (np.ptp(g) + 1e-6)
    sun = 1.0 + strength * 0.5 * g                             # brighter towards the sun
    gain = np.stack([sun * 0.92, sun * 1.0, sun * 1.1], -1)    # BGR: warm cast

    # Hard cast shadow: a random polygon (pole / person / bag) with a slightly soft edge.
    mask = np.zeros((h, w), np.uint8)
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    pts = np.array([[cx + rng.uniform(-0.6, 0.6) * w, cy + rng.uniform(-0.6, 0.6) * h] for _ in range(5)], np.int32)
    cv2.fillPoly(mask, [cv2.convexHull(pts)], 255)
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3)[..., None]
    shade = np.array([1.1, 0.95, 0.8], np.float32) * (1 - 0.65 * strength)  # skylight is blue
    gain = gain * (1 - m) + gain * shade * m

    # Specular glare on laminated cards.
    hx, hy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    r2 = ((xx - hx) ** 2 + (yy - hy) ** 2) / (rng.uniform(0.05, 0.12) * w) ** 2
    gain = gain + (strength * 0.8 * np.exp(-r2))[..., None]
    return gain


def make_sample(rng: np.random.Generator, kind: str | None = None, size=(1280, 960),
                strength: float = 0.8, max_tilt: float = 0.18, card: np.ndarray | None = None,
                text: str = "") -> Sample:
    """Composite a card into a scene with random perspective and harsh lighting.

    Pass `card` (a flat BGR image, e.g. a real ID-card specimen scan from Wikimedia
    Commons) to make "semi-real" samples: real card artwork, synthetic camera + light.
    """
    if card is None:
        kind = kind or ("id" if rng.random() < 0.5 else "tag")
        card, text = make_card(kind, rng)
    else:
        kind = kind or "real-card"
        long_side = max(card.shape[:2])
        if long_side > 1100:  # keep the card at a size comparable to the rendered ones
            s = 1100 / long_side
            card = cv2.resize(card, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    W, H = size
    ch, cw = card.shape[:2]

    # Destination quad: a centred rectangle of random scale/rotation with independent corner jitter.
    s = rng.uniform(0.55, 0.8) * min(W / cw, H / ch)
    rot = rng.uniform(-25, 25)
    rect = cv2.boxPoints(((W / 2 + rng.uniform(-0.08, 0.08) * W, H / 2 + rng.uniform(-0.08, 0.08) * H),
                          (cw * s, ch * s), rot))
    from .detect import order_corners
    dst = order_corners(rect)
    dst = dst + rng.uniform(-max_tilt, max_tilt, (4, 2)).astype(np.float32) * np.array([cw * s, ch * s]) * 0.5
    dst = order_corners(dst).astype(np.float32)
    src = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(card, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((ch, cw), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    scene = _background(H, W, rng) * (1 - mask) + warped * mask

    scene = scene * _harsh_light(H, W, rng, strength)
    scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.3, 1.0))
    scene = scene + rng.normal(0, 4, scene.shape)
    scene = np.clip(scene, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 92))])
    scene = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return Sample(scene, dst, text, kind, card)


def write_dataset(out_dir: str, n: int = 30, seed: int = 0, strength: float = 0.8) -> list[str]:
    """Write n samples as <out_dir>/<id>.jpg + <id>.json (corners, text, kind)."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        smp = make_sample(rng, strength=strength)
        stem = os.path.join(out_dir, f"synth_{i:03d}_{smp.kind}")
        cv2.imwrite(stem + ".jpg", smp.image)
        with open(stem + ".json", "w") as fh:
            json.dump({"corners": smp.corners.tolist(), "text": smp.text, "kind": smp.kind}, fh, indent=1)
        paths.append(stem + ".jpg")
    return paths
