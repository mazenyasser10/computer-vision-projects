"""Disease severity as the fraction of leaf area that is diseased.

Pipeline per image:
  1. resize so the longer side is 512 px
  2. leaf mask: Lab b* + Otsu (plus clearly green pixels), largest blob,
     holes filled so dark or pale lesions inside the leaf still count as leaf
     area. In field photos (the rough mask covers much of the image border)
     GrabCut, seeded with that mask and a border background strip, trims the
     neighbouring leaves and soil
  3. lesion mask: leaf pixels that are not healthy green tissue, i.e. hue
     outside the green band (yellow, brown, orange), dark necrotic tissue,
     or washed-out grey/white tissue; a small opening removes speckle
  4. severity = lesion pixels / leaf pixels, graded into four bands

The bands follow the common idea of reporting percent leaf area affected
(as in visual severity scales); the cut-offs are our own choice for a
farmer-readable label, not an agronomic standard.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


MAX_SIDE = 512

# OpenCV hue is 0..179 (degrees / 2). Healthy tomato foliage sits roughly in
# 60..170 degrees; yellowing starts below that, browning well below it.
GREEN_HUE = (30, 100)
MIN_SAT = 15        # below this the tissue is grey/white (mould, dead tissue)
MIN_VAL = 25        # below this the tissue is black/necrotic whatever its hue

# Run GrabCut only when the rough leaf mask covers more than this share of
# the image border (cluttered field photo, not a leaf on a plain background).
FIELD_BORDER = 0.15

# Upper bounds (in % of leaf area) for each grade.
GRADES = [
    (2.0, "none"),
    (10.0, "low"),
    (25.0, "moderate"),
    (100.0, "high"),
]


@dataclass
class Severity:
    percent: float          # diseased share of the leaf, 0..100
    grade: str              # none / low / moderate / high
    leaf_mask: np.ndarray   # uint8, 255 = leaf (at the resized scale)
    lesion_mask: np.ndarray # uint8, 255 = diseased tissue
    image: np.ndarray       # the resized BGR image the masks refer to


def grade_of(percent: float) -> str:
    for upper, name in GRADES:
        if percent <= upper:
            return name
    return GRADES[-1][1]


def _resize(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return bgr.copy()
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill every hole enclosed by the mask's outer contours."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
    return out


def leaf_mask(bgr: np.ndarray) -> np.ndarray:
    """Leaf (healthy + diseased tissue) vs background.

    Uses the Lab b* channel: leaf tissue, green or yellow or brown, is on the
    yellow side (b* > 128), while grey/purple backgrounds and their shadows
    sit near or below 128. Otsu picks the threshold; clearly green pixels are
    added (dark green tissue can have a low b*), then the largest blob is kept
    and its holes (dark lesions) are filled.
    """
    b = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 2]
    b = cv2.GaussianBlur(b, (5, 5), 0)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Dark green tissue can have a low b*; add clearly green pixels too.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (GREEN_HUE[0], 40, 20), (GREEN_HUE[1], 255, 255))
    m = cv2.bitwise_or(m, green)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == biggest, 255, 0).astype(np.uint8)
    m = fill_holes(m)
    if m.mean() < 255 * 0.05:   # segmentation failed: use the whole frame
        m[:] = 255
    return m


def border_fraction(mask: np.ndarray) -> float:
    """Share of the image border covered by the mask. A leaf shot on a plain
    background rarely touches the border; a field photo's rough mask does."""
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float((edge > 0).mean())


def refine_grabcut(bgr: np.ndarray, mask: np.ndarray, iters: int = 4) -> np.ndarray:
    """Tighten a rough leaf mask with GrabCut.

    The rough mask is 'probably leaf', everything else 'probably background',
    and a thin strip along the image border is 'surely background'. In field
    photos this separates the photographed leaf from the leaves and soil
    behind it. If GrabCut collapses (e.g. a photo of a whole canopy), the
    rough mask is returned unchanged.
    """
    h, w = mask.shape
    gc = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    b = max(2, int(0.03 * min(h, w)))
    gc[:b, :] = gc[-b:, :] = cv2.GC_BGD
    gc[:, :b] = gc[:, -b:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(bgr, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:       # e.g. no background pixels at all
        return mask
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        out = np.where(lab == biggest, 255, 0).astype(np.uint8)
    out = fill_holes(out)
    if out.mean() < 255 * 0.05:
        return mask
    return out


def lesion_mask(bgr: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= GREEN_HUE[0]) & (h <= GREEN_HUE[1]) & (s >= MIN_SAT) & (v >= MIN_VAL)
    # Blue/purple pixels are background or shadow that slipped into the leaf
    # mask; no tomato lesion has that colour.
    bluish = (h > GREEN_HUE[1]) & (h < 170) & (s >= MIN_SAT) & (v >= MIN_VAL)
    m = np.where((leaf > 0) & ~green & ~bluish, 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)


def measure(bgr: np.ndarray) -> Severity:
    img = _resize(bgr)
    leaf = leaf_mask(img)
    if border_fraction(leaf) > FIELD_BORDER:   # cluttered field photo
        leaf = refine_grabcut(img, leaf)
    les = lesion_mask(img, leaf)
    # Erode the leaf a little before counting: the leaf border often has a
    # thin non-green halo (shadow, background blending) that is not disease.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = cv2.erode(leaf, k)
    les = cv2.bitwise_and(les, inner)
    pct = 100.0 * (les > 0).sum() / max((inner > 0).sum(), 1)
    return Severity(round(pct, 1), grade_of(pct), leaf, les, img)


def overlay(sev: Severity) -> np.ndarray:
    """BGR picture: background dimmed, leaf outlined, lesions painted red."""
    img = sev.image.copy()
    out = img.copy()
    bg = sev.leaf_mask == 0
    out[bg] = (img[bg] * 0.35).astype(np.uint8)
    red = np.zeros_like(img)
    red[:] = (40, 40, 230)
    les = sev.lesion_mask > 0
    out[les] = cv2.addWeighted(img, 0.35, red, 0.65, 0)[les]
    contours, _ = cv2.findContours(sev.leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out
