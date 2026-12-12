"""Find the four corner markers and warp the photo onto the canonical sheet."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from .layout import SheetLayout


class SheetNotFound(RuntimeError):
    pass


@dataclass
class Rectified:
    image: np.ndarray        # canonical grayscale sheet
    homography: np.ndarray   # photo -> canonical
    corners: np.ndarray      # marker centres in the photo (TL, TR, BR, BL)
    rotation: int            # 0/90/180/270: how far the sheet was turned


def _resize_for_detection(gray: np.ndarray, max_side: int = 1600):
    f = min(1.0, max_side / max(gray.shape))
    if f < 1.0:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return gray, f


def find_marker_candidates(gray: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Return (centre, area) of solid, square-ish dark blobs."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    block = max(31, (min(gray.shape) // 20) | 1)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15)
    # Close small holes left by glare on the printed squares.
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (min(gray.shape) * 0.015) ** 2
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(cv2.contourArea(hull), 1)
        approx = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
        (w, h) = cv2.minAreaRect(c)[1]
        aspect = min(w, h) / max(w, h, 1)
        # A (perspective-distorted) square fills its 4-corner polygon; a filled
        # round bubble is ~1.57x larger than the quad approxPolyDP fits in it.
        quad_fill = area / max(cv2.contourArea(approx), 1)
        if solidity > 0.9 and len(approx) == 4 and aspect > 0.6 and quad_fill < 1.2:
            m = cv2.moments(c)
            out.append((np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]], np.float32), area))
    return out


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (image axes)."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise starting roughly from the left/top
    tl = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -tl, axis=0)


def _quad_area(p: np.ndarray) -> float:
    return float(cv2.contourArea(p.astype(np.float32)))


def pick_four(cands) -> np.ndarray:
    """Pick the 4 candidates (of the largest few) that enclose the biggest,
    roughly A4-shaped quadrilateral of similarly sized squares."""
    if len(cands) < 4:
        raise SheetNotFound(f"found {len(cands)} corner markers, need 4")
    cands = sorted(cands, key=lambda t: -t[1])[:10]
    best, best_score = None, -1.0
    for combo in itertools.combinations(cands, 4):
        areas = np.array([a for _, a in combo])
        if areas.min() < 0.5 * areas.max():
            continue
        pts = _order_corners(np.array([p for p, _ in combo]))
        # Opposite sides of the quad should have an A4-like ratio (portrait or
        # landscape), allowing for perspective.
        sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        ratio = (sides[0] + sides[2]) / max(sides[1] + sides[3], 1)
        ratio = max(ratio, 1 / max(ratio, 1e-6))
        if not (1.1 < ratio < 1.9):
            continue
        score = _quad_area(pts)
        if score > best_score:
            best, best_score = pts, score
    if best is None:
        raise SheetNotFound("could not find 4 similarly sized corner markers")
    return best


def rectify(image: np.ndarray, layout: SheetLayout) -> Rectified:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small, f = _resize_for_detection(gray)
    corners = pick_four(find_marker_candidates(small)) / f

    W, H = layout.canonical_size
    dst = layout.marker_centers_mm() * layout.px_per_mm
    ox, oy = layout.orient_mark_mm
    om = np.array([ox, oy]) * layout.px_per_mm
    rr = max(2, int(layout.orient_mark_size_mm * layout.px_per_mm * 0.3))

    # Try the 4 cyclic assignments; keep the one where the orientation mark is dark.
    best = None
    for k in range(4):
        src = np.roll(corners, -k, axis=0)
        Hm = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
        warped = cv2.warpPerspective(gray, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                     borderValue=255)
        patch = warped[int(om[1]) - rr:int(om[1]) + rr, int(om[0]) - rr:int(om[0]) + rr]
        # compare with paper just right of the mark
        ref = warped[int(om[1]) - rr:int(om[1]) + rr, int(om[0]) + 4 * rr:int(om[0]) + 6 * rr]
        contrast = float(ref.mean()) - float(patch.mean())
        if best is None or contrast > best[0]:
            best = (contrast, warped, Hm, src, k)
    contrast, warped, Hm, src, k = best
    if contrast < 40:
        raise SheetNotFound("orientation mark not found; is this the right template?")
    return Rectified(warped, Hm, src, rotation=90 * k)
