"""Synthetic filled sheets + phone-photo simulation.

Used for development, tests and the main benchmark, since real photos of this template do not exist publicly.
Every generated image comes with a ground-truth JSON."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .grading import save_key
from .layout import SheetLayout
from .template import render_template

DPI = 200  # resolution of the "paper" before it is photographed


def _mark(img, c, r, rng, kind):
    """Draw a pen/pencil mark centred at c (px) on a bubble of radius r (px)."""
    x, y = c
    if kind in ("fill", "light", "erased"):
        ink = {"fill": rng.integers(15, 70), "light": rng.integers(120, 150),
               "erased": rng.integers(195, 225)}[kind]
        cover = rng.uniform(0.85, 1.1) if kind != "erased" else rng.uniform(0.6, 1.0)
        ax = (int(r * cover * rng.uniform(0.9, 1.05)), int(r * cover * rng.uniform(0.9, 1.05)))
        off = rng.normal(0, r * 0.08, 2)
        layer = img.copy()
        cv2.ellipse(layer, (int(x + off[0]), int(y + off[1])), ax, rng.uniform(0, 180), 0, 360,
                    int(ink), -1, cv2.LINE_AA)
        # pencil texture: a few lighter scribble lines inside the mark
        for _ in range(rng.integers(0, 4)):
            p1 = (int(x + rng.uniform(-r, r) * 0.7), int(y + rng.uniform(-r, r) * 0.7))
            p2 = (int(x + rng.uniform(-r, r) * 0.7), int(y + rng.uniform(-r, r) * 0.7))
            cv2.line(layer, p1, p2, int(min(255, ink + 60)), 1, cv2.LINE_AA)
        np.minimum(img, layer, out=img)
    elif kind == "tick":
        t = max(2, int(r * 0.25))
        pts = np.array([[x - r * 0.8, y], [x - r * 0.1, y + r * 0.7], [x + r, y - r]], np.int32)
        cv2.polylines(img, [pts], False, int(rng.integers(20, 60)), t, cv2.LINE_AA)


def fill_sheet(layout: SheetLayout, student_id: str, picks: list[list[tuple[int, str]]],
               rng: np.random.Generator) -> np.ndarray:
    """`picks[q]` is a list of (choice_index, mark_kind)."""
    img = render_template(layout, dpi=DPI)
    s = DPI / 25.4
    r = layout.bubble_radius_mm * s
    idb = layout.id_bubbles_mm() * s
    for d, ch in enumerate(student_id):
        _mark(img, idb[d, int(ch)], r, rng, "fill")
        cv2.putText(img, ch, (int(idb[d, 0, 0] - r * 0.6), int(idb[d, 0, 1] - 5.5 * s)),
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.9, 40, 2, cv2.LINE_AA)
    qb = layout.question_bubbles_mm() * s
    for q, marks in enumerate(picks):
        for c, kind in marks:
            _mark(img, qb[q, c], r, rng, kind)
    return img


def photograph(sheet: np.ndarray, rng: np.random.Generator, hard: bool = False,
               rotate180: bool = False) -> np.ndarray:
    """Place the sheet on a desk and take a crooked, unevenly lit phone photo."""
    sh, sw = sheet.shape
    if rotate180:
        sheet = cv2.rotate(sheet, cv2.ROTATE_180)
    out_w, out_h = 1800, 2400
    bg = np.full((out_h, out_w, 3), rng.integers(60, 200, 3), np.uint8)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (out_h // 8, out_w // 8)).astype(np.float32), (0, 0), 2)
    bg = np.clip(bg + cv2.resize(noise, (out_w, out_h))[..., None], 0, 255).astype(np.uint8)

    scale = rng.uniform(0.75, 0.9) * min(out_w / sw, out_h / sh)
    cw, ch = sw * scale, sh * scale
    cx, cy = out_w / 2 + rng.uniform(-0.05, 0.05) * out_w, out_h / 2 + rng.uniform(-0.04, 0.04) * out_h
    ang = np.deg2rad(rng.uniform(-12, 12) if hard else rng.uniform(-5, 5))
    base = np.array([[-cw / 2, -ch / 2], [cw / 2, -ch / 2], [cw / 2, ch / 2], [-cw / 2, ch / 2]])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    # Perspective / tilt. Re-draw until the whole page is in frame: the user is
    # told to keep all 4 corner squares in the photo.
    for _ in range(50):
        jitter = rng.normal(0, (0.045 if hard else 0.02) * cw, (4, 2))
        dst = (base @ R.T + [cx, cy] + jitter).astype(np.float32)
        if (dst.min(axis=0) > 10).all() and (dst.max(axis=0) < [out_w - 10, out_h - 10]).all():
            break
    else:
        dst = (base @ R.T * 0.9 + [cx, cy]).astype(np.float32)
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    H = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    tint = rng.uniform(0.9, 1.0, 3)
    paper = (paper * tint).astype(np.uint8)
    warped = cv2.warpPerspective(paper, H, (out_w, out_h))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), H, (out_w, out_h))
    img = np.where(mask[..., None] > 0, warped, bg).astype(np.float32)

    # Uneven illumination: linear gradient + vignette + optional soft shadow.
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    gdir = rng.normal(size=2)
    gdir /= np.linalg.norm(gdir)
    grad = ((xx / out_w - 0.5) * gdir[0] + (yy / out_h - 0.5) * gdir[1])
    light = 1.0 + grad * rng.uniform(0.2, 0.5 if hard else 0.3)
    vig = 1 - 0.25 * (((xx - out_w / 2) / out_w) ** 2 + ((yy - out_h / 2) / out_h) ** 2) * 2
    light *= vig
    if hard or rng.random() < 0.3:
        shadow = np.zeros((out_h, out_w), np.float32)
        p = (rng.uniform(0, out_w, (3, 2))).astype(np.int32)
        cv2.fillConvexPoly(shadow, cv2.convexHull(p), 1.0)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 60)
        light *= 1 - rng.uniform(0.2, 0.4) * shadow
    img = img * light[..., None] * rng.uniform(0.8, 1.05)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.6 if hard else 1.0))
    img += rng.normal(0, rng.uniform(2, 7), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 90))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def simulate_class(layout: SheetLayout, n_students: int, n_questions: int, rng: np.random.Generator,
                   anomaly_rate: float = 0.01):
    """Answer key + per-student picks driven by a 1-parameter IRT model, so
    the item analysis has something realistic to find."""
    letters = layout.choice_letters
    key = [letters[i] for i in rng.integers(0, layout.num_choices, n_questions)]
    difficulty = rng.normal(0, 1, n_questions)
    students = []
    for _ in range(n_students):
        ability = rng.normal(0.3, 1)
        sid = "".join(str(d) for d in rng.integers(0, 10, layout.id_digits))
        picks, truth, expect_flag = [], [], []
        for q in range(n_questions):
            k = letters.index(key[q])
            p = 1 / (1 + np.exp(-1.7 * (ability - difficulty[q])))
            choice = k if rng.random() < p else int(rng.choice([c for c in range(layout.num_choices) if c != k]))
            u = rng.random()
            if u < 0.03:
                picks.append([]); truth.append(""); expect_flag.append("")
            elif u < 0.03 + anomaly_rate:
                other = int(rng.choice([c for c in range(layout.num_choices) if c != choice]))
                picks.append([(choice, "fill"), (other, "fill")]); truth.append("MULTI"); expect_flag.append("multiple")
            elif u < 0.03 + 2 * anomaly_rate:
                picks.append([(choice, "light")]); truth.append(letters[choice]); expect_flag.append("ambiguous")
            elif u < 0.03 + 3 * anomaly_rate:
                old = int(rng.choice([c for c in range(layout.num_choices) if c != choice]))
                picks.append([(old, "erased"), (choice, "fill")]); truth.append(letters[choice]); expect_flag.append("maybe")
            else:
                picks.append([(choice, "fill")]); truth.append(letters[choice]); expect_flag.append("")
        students.append({"student_id": sid, "picks": picks, "truth": truth, "expect_flag": expect_flag})
    return key, students


def generate_dataset(out_dir: str | Path, n: int = 20, n_questions: int = 40, seed: int = 0,
                     layout: SheetLayout | None = None, hard_fraction: float = 0.3) -> Path:
    layout = layout or SheetLayout()
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    key, students = simulate_class(layout, n, n_questions, rng)
    save_key(key, out / "answer_key.csv")
    for i, st in enumerate(students):
        sheet = fill_sheet(layout, st["student_id"], st["picks"], rng)
        hard = rng.random() < hard_fraction
        photo = photograph(sheet, rng, hard=hard, rotate180=(i % 7 == 6))
        name = f"sheet_{i + 1:03d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "truth" / f"{name}.json").write_text(json.dumps(
            {"student_id": st["student_id"], "answers": st["truth"],
             "expect_flag": st["expect_flag"], "hard": bool(hard)}, indent=1))
    return out
