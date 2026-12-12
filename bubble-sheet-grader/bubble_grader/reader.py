"""Read bubbles on a rectified sheet: adaptive threshold -> bubble contours ->
fill ratio per bubble -> decision per question (with review flags)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .layout import SheetLayout

BLANK = ""          # no answer
MULTIPLE = "MULTI"  # more than one bubble clearly filled


@dataclass
class Thresholds:
    """Decision thresholds on the per-bubble fill score (0 = clean paper,
    1 = as dark as the printed corner markers).

    The absolute thresholds are rescaled per sheet: the student's own typical
    mark darkness is estimated, so a soft-pencil sheet is judged against its
    own marks rather than against a black-pen sheet."""
    filled_rel: float = 0.72  # marked if score >= filled_rel * typical mark
    blank_rel: float = 0.3    # empty if score <  blank_rel  * typical mark
    filled_min: float = 0.30  # never call anything lighter than this "filled"
    blank_min: float = 0.12
    default_typical: float = 0.85
    min_gap: float = 0.25

    def for_sheet(self, tops: np.ndarray) -> tuple[float, float, float]:
        strong = tops[tops > self.filled_min]
        typical = float(np.median(strong)) if len(strong) >= 3 else self.default_typical
        typical = min(max(typical, 0.4), 1.0)
        return (max(self.filled_min, self.filled_rel * typical),
                max(self.blank_min, self.blank_rel * typical), typical)


@dataclass
class QuestionRead:
    answer: str                 # letter, BLANK or MULTIPLE
    ratios: list[float]
    flag: str = ""              # "", "multiple", "ambiguous"


@dataclass
class SheetRead:
    questions: list[QuestionRead]
    student_id: str
    id_flags: list[str] = field(default_factory=list)
    bubble_detect_rate: float = 1.0
    centers_px: np.ndarray | None = None   # (Q, C, 2) refined bubble centres
    id_centers_px: np.ndarray | None = None
    thresholds: tuple = ()                  # (filled, blank, typical mark) used

    @property
    def flags(self) -> list[str]:
        out = [f"Q{i + 1}:{q.flag}" for i, q in enumerate(self.questions) if q.flag]
        return out + self.id_flags


def binarize(gray: np.ndarray, layout: SheetLayout) -> np.ndarray:
    """Adaptive threshold (ink = 255). Block ~ 4 bubble radii so that a fully
    filled bubble is still darker than its neighbourhood mean."""
    r = layout.bubble_radius_mm * layout.px_per_mm
    block = int(round(r * 5)) | 1
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 12)


def detect_bubble_contours(binary: np.ndarray, layout: SheetLayout) -> np.ndarray:
    """Centres of circular contours with roughly the bubble's size."""
    r = layout.bubble_radius_mm * layout.px_per_mm
    target = np.pi * r * r
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in contours:
        a = cv2.contourArea(c)
        if not (0.5 * target < a < 1.8 * target):
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / max(per * per, 1)
        if circ < 0.7:
            continue
        (x, y), _ = cv2.minEnclosingCircle(c)
        pts.append((x, y))
    return np.array(pts, np.float32).reshape(-1, 2)


def snap_to_detected(expected: np.ndarray, detected: np.ndarray, tol: float):
    """Move each expected centre to the nearest detected contour within `tol`.
    Returns refined centres and the fraction that found a match."""
    flat = expected.reshape(-1, 2).copy()
    if len(detected) == 0:
        return expected, 0.0
    d = np.linalg.norm(flat[:, None, :] - detected[None, :, :], axis=2)
    j = d.argmin(axis=1)
    ok = d[np.arange(len(flat)), j] < tol
    flat[ok] = detected[j[ok]]
    # Residual shift of matched bubbles is applied to unmatched ones so a small
    # global misregistration is corrected everywhere.
    if ok.any() and (~ok).any():
        shift = np.median(detected[j[ok]] - expected.reshape(-1, 2)[ok], axis=0)
        flat[~ok] += shift
    return flat.reshape(expected.shape), float(ok.mean())


def darkness_map(gray: np.ndarray, layout: SheetLayout) -> np.ndarray:
    """Illumination-normalised darkness in [0, 1]: 0 = local paper colour,
    1 = as dark as the printed corner markers. The paper colour is estimated by
    a grey closing that is larger than a bubble, so marks are removed from it."""
    s = layout.px_per_mm
    k = int(layout.bubble_radius_mm * s * 3) | 1
    g = gray.astype(np.float32)
    paper = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 2)
    dark = 1.0 - g / np.maximum(paper, 1)
    # Reference: the solid printed markers.
    h = int(layout.marker_size_mm * s * 0.3)
    refs = []
    for cx, cy in layout.marker_centers_mm() * s:
        cx, cy = int(cx), int(cy)
        ink = np.median(g[cy - h:cy + h, cx - h:cx + h])
        ring = np.median(g[cy - h:cy + h, cx + 4 * h:cx + 6 * h] if cx + 6 * h < g.shape[1]
                         else g[cy - h:cy + h, cx - 6 * h:cx - 4 * h])
        refs.append(1 - ink / max(ring, 1))
    ref = max(0.3, float(np.median(refs)))
    return np.clip(dark / ref, 0, 1)


def fill_ratios(binary: np.ndarray, centers: np.ndarray, radius_px: float) -> np.ndarray:
    """Mean of `binary` (an ink mask or a darkness map) inside a disk of 70 %
    of the bubble radius, so the printed outline is excluded."""
    rin = max(2, int(radius_px * 0.7))
    yy, xx = np.mgrid[-rin:rin + 1, -rin:rin + 1]
    disk = (xx * xx + yy * yy) <= rin * rin
    out = np.zeros(centers.shape[:-1], np.float32)
    H, W = binary.shape
    for idx in np.ndindex(out.shape):
        x, y = np.round(centers[idx]).astype(int)
        if rin <= x < W - rin and rin <= y < H - rin:
            patch = binary[y - rin:y + rin + 1, x - rin:x + rin + 1]
            out[idx] = patch[disk].mean()
    return out


def decide(ratios: np.ndarray, labels: str, filled: float, blank: float, min_gap: float) -> QuestionRead:
    order = np.argsort(-ratios)
    top, second = ratios[order[0]], ratios[order[1]]
    n_filled = int((ratios >= filled).sum())
    n_amb = int(((ratios >= blank) & (ratios < filled)).sum())
    r = [round(float(x), 3) for x in ratios]
    if n_filled >= 2:
        return QuestionRead(MULTIPLE, r, "multiple")
    if n_filled == 1:
        if n_amb > 0:  # e.g. a badly erased second answer
            return QuestionRead(labels[order[0]], r, "ambiguous")
        return QuestionRead(labels[order[0]], r)
    if n_amb > 0:
        # Only faint marks: best guess is the darkest, but a human should look.
        return QuestionRead(labels[order[0]] if top - second >= min_gap / 2 else BLANK, r, "ambiguous")
    return QuestionRead(BLANK, r)


def read_sheet(gray: np.ndarray, layout: SheetLayout, th: Thresholds | None = None) -> SheetRead:
    th = th or Thresholds()
    s = layout.px_per_mm
    r = layout.bubble_radius_mm * s
    binary = binarize(gray, layout)
    detected = detect_bubble_contours(binary, layout)

    qc, rate_q = snap_to_detected(layout.question_bubbles_mm() * s, detected, tol=0.6 * r)
    ic, rate_i = snap_to_detected(layout.id_bubbles_mm() * s, detected, tol=0.6 * r)

    dark = darkness_map(gray, layout)
    qr = fill_ratios(dark, qc, r)
    ir = fill_ratios(dark, ic, r)
    filled, blank, typical = th.for_sheet(np.concatenate([qr.max(axis=1), ir.max(axis=1)]))
    questions = [decide(qr[q], layout.choice_letters, filled, blank, th.min_gap)
                 for q in range(layout.num_questions)]

    digits, id_flags = [], []
    for d in range(layout.id_digits):
        res = decide(ir[d], "0123456789", filled, blank, th.min_gap)
        if res.answer in (BLANK, MULTIPLE) or res.flag:
            id_flags.append(f"ID digit {d + 1}:{res.flag or 'blank'}")
        digits.append(res.answer if res.answer not in (BLANK, MULTIPLE) else "?")
    n_total = qc.size // 2 + ic.size // 2
    rate = (rate_q * (qc.size // 2) + rate_i * (ic.size // 2)) / n_total
    return SheetRead(questions, "".join(digits), id_flags, rate, qc, ic,
                     thresholds=(round(filled, 3), round(blank, 3), round(typical, 3)))
