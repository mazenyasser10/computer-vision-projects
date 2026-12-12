"""Render the printable answer-sheet template (PNG and PDF)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .layout import PAGE_H_MM, PAGE_W_MM, SheetLayout

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, s, txt, x_mm, y_mm, h_mm=3.0, thick_mm=0.3, center=False):
    scale = h_mm * s / 22.0
    thick = max(1, round(thick_mm * s))
    (w, _), _ = cv2.getTextSize(txt, FONT, scale, thick)
    x = round(x_mm * s) - (w // 2 if center else 0)
    y = round(y_mm * s + h_mm * s / 2)  # y_mm is the vertical centre of the text
    cv2.putText(img, txt, (x, y), FONT, scale, 0, thick, cv2.LINE_AA)


def render_template(layout: SheetLayout, dpi: float = 300, title: str = "CSE381 - Answer Sheet") -> np.ndarray:
    """Return a grayscale uint8 image of the blank sheet at `dpi`."""
    layout.validate()
    s = dpi / 25.4
    img = np.full((round(PAGE_H_MM * s), round(PAGE_W_MM * s)), 255, np.uint8)

    def P(x, y):
        return (round(x * s), round(y * s))

    # Corner markers + orientation mark.
    h = layout.marker_size_mm / 2
    for cx, cy in layout.marker_centers_mm():
        cv2.rectangle(img, P(cx - h, cy - h), P(cx + h, cy + h), 0, -1)
    ox, oy = layout.orient_mark_mm
    oh = layout.orient_mark_size_mm / 2
    cv2.rectangle(img, P(ox - oh, oy - oh), P(ox + oh, oy + oh), 0, -1)

    # Header.
    _text(img, s, title, PAGE_W_MM / 2 + 8, 15, h_mm=5, thick_mm=0.5, center=True)
    _text(img, s, "Name: ______________________________", 32, 28, h_mm=3.2)
    _text(img, s, "Date: ____________", 140, 28, h_mm=3.2)
    _text(img, s, "Fill ONE bubble per question completely with a dark pen or pencil. "
                  "Erase cleanly.", 32, 35, h_mm=2.4, thick_mm=0.2)

    r = layout.bubble_radius_mm
    line = max(1, round(0.25 * s))

    # Student ID grid.
    idb = layout.id_bubbles_mm()
    _text(img, s, "Student ID", idb[0, 0, 0] - r, layout.id_origin_mm[1] - 10, h_mm=3)
    for d in range(layout.id_digits):
        x = idb[d, 0, 0]
        # handwriting box above each digit column
        cv2.rectangle(img, P(x - 3, layout.id_origin_mm[1] - 7.5), P(x + 3, layout.id_origin_mm[1] - 3), 0, line)
        for v in range(10):
            cv2.circle(img, P(*idb[d, v]), round(r * s), 0, line, cv2.LINE_AA)
    for v in range(10):
        _text(img, s, str(v), idb[0, v, 0] - 7, idb[0, v, 1], h_mm=2.6, thick_mm=0.25, center=True)

    # Exam-info box to the right of the ID grid (free text, not read).
    bx = idb[-1, 0, 0] + 15
    _text(img, s, "Course: ____________", bx, layout.id_origin_mm[1], h_mm=3)
    _text(img, s, "Exam:   ____________", bx, layout.id_origin_mm[1] + 10, h_mm=3)
    _text(img, s, "Section: ___________", bx, layout.id_origin_mm[1] + 20, h_mm=3)
    _text(img, s, "Do not write near the black squares.", bx, layout.id_origin_mm[1] + 34,
          h_mm=2.4, thick_mm=0.2)

    # Questions.
    qb = layout.question_bubbles_mm()
    n_cols = -(-layout.num_questions // layout.questions_per_column)
    for col in range(n_cols):
        q0 = col * layout.questions_per_column
        for c, letter in enumerate(layout.choice_letters):
            _text(img, s, letter, qb[q0, c, 0], qb[q0, c, 1] - 6, h_mm=2.6, center=True)
    for q in range(layout.num_questions):
        _text(img, s, f"{q + 1:>2}", qb[q, 0, 0] - 11, qb[q, 0, 1], h_mm=2.6, thick_mm=0.25)
        for c in range(layout.num_choices):
            cv2.circle(img, P(*qb[q, c]), round(r * s), 0, line, cv2.LINE_AA)
    return img


def save_template(layout: SheetLayout, out: str | Path, dpi: float = 300, title: str | None = None) -> list[Path]:
    """Save the template. A `.pdf` path also writes a `.png` next to it."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = {"title": title} if title else {}
    img = render_template(layout, dpi=dpi, **kw)
    written = []
    png = out.with_suffix(".png")
    cv2.imwrite(str(png), img)
    written.append(png)
    if out.suffix.lower() == ".pdf":
        from PIL import Image

        Image.fromarray(img).convert("1").save(out, "PDF", resolution=dpi)
        written.append(out)
    return written
