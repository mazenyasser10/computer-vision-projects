"""Template-free bubble inspection for *any* bubble sheet photo.

The main grader needs our own printed template (corner squares + known
layout). Real OMR photos from the internet use other layouts, so this module
runs only the template-independent half of the pipeline on them:

    adaptive threshold -> circular contours -> estimate bubble size ->
    illumination-normalised fill score -> filled / empty / ambiguous

It is used to check that the fill score and the adaptive thresholds behave on
real ink, paper, cameras and scanners, not just on synthetic sheets.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .reader import Thresholds  # noqa: F401  (kept for API symmetry)


@dataclass
class Inspection:
    centers: np.ndarray   # (N, 2) in the working image
    radius: float
    scores: np.ndarray    # (N,)
    labels: list[str]     # "filled" | "empty" | "ambiguous"
    filled_thr: float
    blank_thr: float
    image: np.ndarray     # working (resized) BGR image

    @property
    def counts(self) -> dict:
        return {k: self.labels.count(k) for k in ("filled", "empty", "ambiguous")}


def _work_image(img: np.ndarray, max_side: int = 1600) -> np.ndarray:
    f = min(1.0, max_side / max(img.shape[:2]))
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img.copy()


def find_bubbles(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Circular contours of the most common size = the bubbles."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(15, (min(gray.shape) // 40) | 1)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 8)
    contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    min_r, max_r = min(gray.shape) / 250, min(gray.shape) / 15
    cand = []
    for c in contours:
        a = cv2.contourArea(c)
        if a < np.pi * min_r ** 2 or a > np.pi * max_r ** 2:
            continue
        per = cv2.arcLength(c, True)
        if 4 * np.pi * a / max(per * per, 1) < 0.75:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if a / (np.pi * r * r) < 0.7:  # must fill its enclosing circle
            continue
        cand.append((x, y, r))
    if not cand:
        return np.zeros((0, 2), np.float32), 0.0
    cand = np.array(cand, np.float32)
    # Dominant radius: mode of a log-radius histogram.
    lr = np.log(cand[:, 2])
    hist, edges = np.histogram(lr, bins=30)
    i = hist.argmax()
    r0 = float(np.exp((edges[i] + edges[i + 1]) / 2))
    keep = cand[(cand[:, 2] > 0.75 * r0) & (cand[:, 2] < 1.3 * r0)]
    # Merge duplicates (outer and inner contour of the same printed ring).
    out = []
    for x, y, r in sorted(keep.tolist(), key=lambda t: -t[2]):
        if all((x - ox) ** 2 + (y - oy) ** 2 > (0.6 * r0) ** 2 for ox, oy in out):
            out.append((x, y))
    return np.array(out, np.float32), float(np.median(keep[:, 2]))


def bubble_scores(gray: np.ndarray, centers: np.ndarray, r: float) -> np.ndarray:
    g = gray.astype(np.float32)
    k = int(r * 6) | 1
    paper = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = cv2.GaussianBlur(paper, (0, 0), k / 2)
    dark = np.clip(1.0 - g / np.maximum(paper, 1), 0, 1)
    ref = max(0.3, float(np.percentile(dark, 99.7)))  # darkest print/ink on the page
    dark = np.clip(dark / ref, 0, 1)
    rin = max(1, int(r * 0.6))
    yy, xx = np.mgrid[-rin:rin + 1, -rin:rin + 1]
    disk = xx * xx + yy * yy <= rin * rin
    H, W = g.shape
    s = np.zeros(len(centers), np.float32)
    for i, (x, y) in enumerate(np.round(centers).astype(int)):
        if rin <= x < W - rin and rin <= y < H - rin:
            s[i] = dark[y - rin:y + rin + 1, x - rin:x + rin + 1][disk].mean()
    return s


def sheet_thresholds(scores: np.ndarray, min_contrast: float = 0.2) -> tuple[float, float]:
    """Split scores into "unmarked" and "marked" clusters (Otsu on the 1-D
    scores) and put the thresholds between them. Unlike the main grader, the
    unmarked level is not assumed to be ~0: many real sheets print the letter
    inside each bubble."""
    if len(scores) < 4:
        return 1.0, 0.0
    hist, edges = np.histogram(np.clip(scores, 0, 1), bins=64, range=(0, 1))
    u8 = np.repeat(np.arange(64, dtype=np.uint8) * 4, hist)
    t, _ = cv2.threshold(u8.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    split = (t + 4) / 256
    low, high = scores[scores < split], scores[scores >= split]
    base = float(np.median(low)) if len(low) else 0.0
    top = float(np.median(high)) if len(high) else 1.0
    if top - base < min_contrast:  # one cluster only: nothing is marked
        if base > 0.5:  # ...or everything is (unlikely); flag via ambiguous band
            return base, base - min_contrast
        return max(base + min_contrast * 2, 0.5), base + min_contrast
    return base + 0.6 * (top - base), base + 0.4 * (top - base)


def inspect(img: np.ndarray, th: Thresholds | None = None) -> Inspection:
    work = _work_image(img)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    centers, r = find_bubbles(gray)
    scores = bubble_scores(gray, centers, r) if len(centers) else np.zeros(0, np.float32)
    filled, blank = sheet_thresholds(scores)
    labels = ["filled" if s >= filled else "empty" if s < blank else "ambiguous" for s in scores]
    bgr = work if work.ndim == 3 else cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    return Inspection(centers, r, scores, labels, filled, blank, bgr)


def draw(ins: Inspection) -> np.ndarray:
    img = ins.image.copy()
    col = {"filled": (40, 170, 40), "empty": (200, 160, 60), "ambiguous": (0, 140, 255)}
    for (x, y), lab in zip(ins.centers, ins.labels):
        cv2.circle(img, (int(x), int(y)), int(ins.radius) + 2, col[lab], 2 if lab != "empty" else 1)
    c = ins.counts
    txt = f"bubbles {len(ins.centers)}  filled {c['filled']}  ambiguous {c['ambiguous']}"
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return img
