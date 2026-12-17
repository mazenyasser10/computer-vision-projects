"""Generate synthetic overhead photos of Egyptian coins with ground truth.

Gives exact ground truth for counting and classification: plain background with an
illumination gradient and sensor noise, a printed ArUco reference marker, and
coins drawn at their true diameters with metallic shading, rim, emboss texture
and a soft shadow. 1 EGP coins are drawn bimetallic.

Usage:
    python tools/make_synthetic.py --out data/synthetic --n 30 --seed 0
    python tools/make_synthetic.py --out data/synthetic_hard --n 50 --calib-error 0.06
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coin_counter.calibration import make_marker  # noqa: E402
from coin_counter.denominations import EGYPTIAN_COINS  # noqa: E402

# BGR base colours of the metals.
METAL = {"silver": (175, 178, 180), "gold": (60, 165, 205)}


def _metal_disc(canvas, cx, cy, r, color, rng):
    h, w = canvas.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - cx, yy - cy)
    mask = dist <= r
    base = np.array(color, np.float32)
    # Directional lighting + slight radial falloff gives a metallic look.
    light = 1.0 + 0.18 * ((xx - cx) * -0.6 + (yy - cy) * -0.8) / max(r, 1) - 0.10 * (dist / max(r, 1)) ** 2
    texture = rng.normal(0, 6, (h, w)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (0, 0), 1.2)
    for c in range(3):
        ch = canvas[..., c].astype(np.float32)
        ch[mask] = np.clip(base[c] * light[mask] + texture[mask], 0, 255)
        canvas[..., c] = ch.astype(np.uint8)
    return mask


def paste_real_coin(canvas, cx, cy, r, crop, rng):
    """Paste a square crop of a real coin photo (coin inscribed) at radius r."""
    size = int(round(2 * r))
    angle = rng.uniform(0, 360)
    m = cv2.getRotationMatrix2D((crop.shape[1] / 2, crop.shape[0] / 2), angle, 1.0)
    rot = cv2.warpAffine(crop, m, (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    coin = cv2.resize(rot, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    coin *= rng.uniform(0.85, 1.1)  # exposure variation
    alpha = np.zeros((size, size), np.float32)
    # Sub-pixel disc (shift=4: coordinates in 1/16 px) of exactly radius r, so the pasted
    # coin keeps its true diameter; an integer radius minus 1 px loses ~3 %.
    c16 = int(round((size - 1) / 2 * 16))
    cv2.circle(alpha, (c16, c16), int(round(r * 16)), 1.0, -1, cv2.LINE_AA, shift=4)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)[..., None]
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    roi = canvas[y0:y0 + size, x0:x0 + size].astype(np.float32)
    canvas[y0:y0 + size, x0:x0 + size] = np.clip(alpha * coin + (1 - alpha) * roi, 0, 255).astype(np.uint8)


def draw_coin(canvas, cx, cy, r, denom, rng, coin_bank=None):
    # Soft shadow offset down-right.
    shadow = np.zeros(canvas.shape[:2], np.float32)
    cv2.circle(shadow, (int(cx + 0.08 * r), int(cy + 0.10 * r)), int(r), 1.0, -1, cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 0.15 * r)
    canvas[:] = (canvas.astype(np.float32) * (1 - 0.35 * shadow[..., None])).astype(np.uint8)

    if coin_bank and coin_bank.get(denom.name):
        crops = coin_bank[denom.name]
        paste_real_coin(canvas, cx, cy, r, crops[int(rng.integers(len(crops)))], rng)
        return
    if denom.color == "bimetal":
        # 1 EGP: silver ring around a gold centre.
        _metal_disc(canvas, cx, cy, r, METAL["silver"], rng)
        _metal_disc(canvas, cx, cy, 0.62 * r, METAL["gold"], rng)
    else:
        _metal_disc(canvas, cx, cy, r, METAL[denom.color], rng)
    # Raised rim and a fake embossed digit/relief.
    rim = tuple(int(v * 0.75) for v in (METAL["gold"] if denom.color == "gold" else METAL["silver"]))
    cv2.circle(canvas, (int(cx), int(cy)), int(r * 0.93), rim, max(1, int(r * 0.04)), cv2.LINE_AA)
    text = denom.name.split()[0]
    scale = r / 40
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    shade = tuple(int(v * 0.8) for v in canvas[int(cy), int(cx)])
    cv2.putText(canvas, text, (int(cx - tw / 2), int(cy + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, scale, shade,
                max(1, int(r / 25)), cv2.LINE_AA)


def make_image(rng, width=1280, height=960, n_coins=None, marker_mm=40.0, touching_prob=0.3, calib_error=0.0,
               coin_bank=None, denominations=EGYPTIAN_COINS):
    px_per_mm = rng.uniform(3.5, 6.0)
    bg_color = np.array(rng.choice([(235, 235, 232), (60, 60, 62), (200, 210, 225), (150, 120, 90)]), np.float32)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    grad = 1.0 + 0.12 * ((xx / width - 0.5) * rng.uniform(-1, 1) + (yy / height - 0.5) * rng.uniform(-1, 1))
    img = np.clip(bg_color[None, None, :] * grad[..., None], 0, 255).astype(np.uint8)

    # Reference marker in a corner, with a white quiet zone like a printout.
    # calib_error simulates a badly printed marker or a tilted camera: the
    # marker's apparent size is off by up to +/- calib_error (fraction).
    side = int(round(marker_mm * px_per_mm * (1 + rng.uniform(-calib_error, calib_error))))
    quiet = int(side * 0.25)
    mx, my = 20 + quiet, 20 + quiet
    cv2.rectangle(img, (mx - quiet, my - quiet), (mx + side + quiet, my + side + quiet), (250, 250, 250), -1)
    img[my:my + side, mx:mx + side] = cv2.cvtColor(make_marker(side), cv2.COLOR_GRAY2BGR)
    forbidden = (0, 0, mx + side + quiet + 10, my + side + quiet + 10)

    n = n_coins if n_coins is not None else int(rng.integers(4, 16))
    placed, truth = [], []
    attempts = 0
    while len(placed) < n and attempts < 5000:
        attempts += 1
        denom = denominations[int(rng.integers(len(denominations)))]
        r = denom.diameter_mm * px_per_mm / 2
        if placed and rng.random() < touching_prob:
            # Place touching an existing coin.
            px, py, pr = placed[int(rng.integers(len(placed)))]
            a = rng.uniform(0, 2 * np.pi)
            cx, cy = px + (pr + r + 1) * np.cos(a), py + (pr + r + 1) * np.sin(a)
        else:
            cx, cy = rng.uniform(r + 5, width - r - 5), rng.uniform(r + 5, height - r - 5)
        if not (r + 5 < cx < width - r - 5 and r + 5 < cy < height - r - 5):
            continue
        if cx - r < forbidden[2] and cy - r < forbidden[3]:
            continue
        if any(np.hypot(cx - x, cy - y) < r + pr + 0.5 for x, y, pr in placed):
            continue
        placed.append((cx, cy, r))
        truth.append({"x": float(cx), "y": float(cy), "denomination": denom.name})
        draw_coin(img, cx, cy, r, denom, rng, coin_bank)

    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    total = sum(next(d.value_egp for d in EGYPTIAN_COINS if d.name == t["denomination"]) for t in truth)
    gt = {"px_per_mm": px_per_mm, "marker_side_mm": marker_mm, "coins": truth, "total_egp": round(total, 2)}
    return img, gt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib-error", type=float, default=0.0,
                    help="max fractional error of the marker scale, e.g. 0.06 for +/-6%%")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.n):
        img, gt = make_image(rng, calib_error=args.calib_error)
        cv2.imwrite(str(out / f"synth_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / f"synth_{i:03d}.json").write_text(json.dumps(gt, indent=2))
    print(f"Wrote {args.n} images to {out}")


if __name__ == "__main__":
    main()
