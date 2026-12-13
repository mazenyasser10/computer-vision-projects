"""Find the four corners of an ID card or luggage tag in a photo.

Strategy (classical, no learning):
  1. Downscale for speed, blur, then try several edge/region maps:
       - Canny with thresholds picked from the image median ("auto Canny"),
       - Otsu threshold of the blurred grey image (card brighter or darker than background),
       - Canny on the saturation channel (helps when grey contrast is killed by shadow).
       - GrabCut foreground mask (colour GMMs keep a shadow-split card in one piece).
  2. For each map, take the largest external contours and approximate their convex hull
     with approxPolyDP. A convex 4-gon that is big enough is a candidate; otherwise the
     hull's minimum-area rectangle is a (penalised) candidate.
  3. Hough-line candidates: 4 straight lines forming two roughly parallel pairs. This
     is what saves the case where a cast shadow continues from the card onto the
     ground and every region-based map merges card + shadow into one blob.
  4. Score every candidate by sqrt(area) x rectangularity x edge-support^2 (fraction of
     the outline that lies on image edges), return the best one at full resolution,
     ordered TL, TR, BR, BL, with sub-pixel corner refinement.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QuadResult:
    corners: np.ndarray  # (4, 2) float32, ordered TL, TR, BR, BL, full-res pixels
    method: str          # which strategy produced it
    score: float


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Sorts by angle around the centroid, then rotates the list so the point with
    the smallest x+y comes first. Works for rotated quads where the classic
    sum/diff trick can return duplicates.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords (y down)
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    v = float(np.median(gray))
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, max(hi, lo + 10))


def _edge_maps(small: np.ndarray):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    canny = cv2.dilate(_auto_canny(blur), k, iterations=1)
    yield "canny", canny

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for name, m in (("otsu", otsu), ("otsu_inv", 255 - otsu)):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=3)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=2)
        yield name, m

    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    yield "saturation", cv2.dilate(_auto_canny(sat), k, iterations=1)

    yield "grabcut", _grabcut_mask(small)


def _grabcut_mask(small: np.ndarray, work: int = 360, border: float = 0.03) -> np.ndarray:
    """Foreground mask from GrabCut, initialised with 'everything except a thin border is maybe-card'.

    GrabCut models card and background as colour GMMs, so a card split in two by a hard
    shadow (or by a coloured header band) still comes out as one region, which plain
    edge/threshold maps often fail to do. Assumes the card does not touch the image border.
    """
    sh, sw = small.shape[:2]
    s = work / float(max(sh, sw))
    tiny = cv2.resize(small, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    th, tw = tiny.shape[:2]
    b = max(2, int(border * max(th, tw)))
    mask = np.zeros((th, tw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(tiny, mask, (b, b, tw - 2 * b, th - 2 * b), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros((sh, sw), np.uint8)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_NEAREST)


# Candidate score = area_frac**AREA_EXP * rectangularity * edge_support**SUPPORT_EXP.
# Picked by a small grid search on synthetic samples; re-tune once real photos exist.
# (An "inside is brighter than outside" polarity term was tried and hurt: coloured header
# bands make the header/body boundary look like a card edge.)
AREA_EXP = 0.5
SUPPORT_EXP = 2.0


def _score(area_frac: float, quad: np.ndarray, support: float) -> float:
    return (area_frac ** AREA_EXP) * _rectangularity(quad) * (support ** SUPPORT_EXP)


def _rectangularity(quad: np.ndarray) -> float:
    """Area of the quad divided by the area of its min-area rectangle (1 = perfect)."""
    area = cv2.contourArea(quad.astype(np.float32))
    (_, _), (w, h), _ = cv2.minAreaRect(quad.astype(np.float32))
    return float(area / (w * h)) if w * h > 0 else 0.0


def _support_edges(small: np.ndarray, dilate: bool = True) -> np.ndarray:
    """Edge map used to *verify* candidates: Canny on L and on saturation, slightly dilated."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    e = cv2.Canny(g, 30, 90) | cv2.Canny(sat, 30, 90)
    return cv2.dilate(e, np.ones((5, 5), np.uint8)) if dilate else e


def _edge_support(edges: np.ndarray, quad: np.ndarray, n: int = 200) -> float:
    """Fraction of points sampled along the quad's sides that land on an edge pixel."""
    h, w = edges.shape
    hits = total = 0
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0, 1, n // 4)[:, None]
        pts = np.round(p + t * (q - p)).astype(int)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts = pts[inside]
        total += len(t)
        hits += int(np.count_nonzero(edges[pts[:, 1], pts[:, 0]]))
    return hits / max(total, 1)


def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def _line_quads(edges: np.ndarray, max_lines: int = 14):
    """Quads built from 4 Hough lines (2 roughly-parallel pairs).

    Region-based maps merge the card with a shadow that continues onto the ground;
    the card's straight sides still show up as Hough lines, so building quads from lines
    recovers the true outline in exactly the case the contour strategies miss.
    """
    h, w = edges.shape
    thr = int(0.12 * min(h, w))
    lines = cv2.HoughLines(edges, 1, np.pi / 180, thr)
    if lines is None:
        return []
    kept: list[tuple[float, float]] = []
    for rho, th in lines[:, 0]:
        if rho < 0:
            rho, th = -rho, th - np.pi
        if all(abs(rho - r) > 12 or min(abs(th - t), 2 * np.pi - abs(th - t)) > np.deg2rad(6) for r, t in kept):
            kept.append((float(rho), float(th)))
        if len(kept) >= max_lines:
            break

    def angdiff(a, b):
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    pairs = [(i, j) for i in range(len(kept)) for j in range(i + 1, len(kept))
             if angdiff(kept[i][1], kept[j][1]) < np.deg2rad(30)]
    quads = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            (i, j), (k, l) = pairs[a], pairs[b]
            if len({i, j, k, l}) < 4 or angdiff(kept[i][1], kept[k][1]) < np.deg2rad(40):
                continue
            pts = [_intersect(kept[x], kept[y]) for x, y in ((i, k), (k, j), (j, l), (l, i))]
            if any(p is None for p in pts):
                continue
            pts = np.array(pts, np.float32)
            if (pts[:, 0] < -0.02 * w).any() or (pts[:, 0] > 1.02 * w).any() \
                    or (pts[:, 1] < -0.02 * h).any() or (pts[:, 1] > 1.02 * h).any():
                continue
            if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
                continue
            quads.append(order_corners(pts))
    return quads


def find_quad(img: np.ndarray, min_area_frac: float = 0.08, work_width: int = 800) -> QuadResult | None:
    """Return the best card/tag quadrilateral, or None if nothing plausible was found."""
    h, w = img.shape[:2]
    scale = work_width / float(max(h, w)) if max(h, w) > work_width else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else img
    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    candidates: list[tuple[float, np.ndarray, str]] = []
    edges_thin = _support_edges(small, dilate=False)
    edges = cv2.dilate(edges_thin, np.ones((5, 5), np.uint8))
    for name, m in _edge_maps(small):
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area_frac * img_area or area > 0.98 * img_area:
                continue
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            quad, method, penalty = None, name, 1.0
            # The hull is convex, so growing epsilon always ends at <= 4 vertices.
            for eps in (0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32)
                    break
                if len(approx) < 4:
                    break
            if quad is None:
                # GUESS: shadow/occlusion broke one edge; a rotated rectangle is a decent fallback,
                # but it cannot model perspective, so it is penalised in the score.
                quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
                method = f"{name}+minAreaRect"
                penalty = 0.7
            # Reject quads touching the image border on all sides (usually the frame itself).
            margin = 2
            touches = np.sum((quad[:, 0] <= margin) | (quad[:, 0] >= sw - 1 - margin)
                             | (quad[:, 1] <= margin) | (quad[:, 1] >= sh - 1 - margin))
            if touches >= 4:
                continue
            qarea = cv2.contourArea(quad)
            if qarea > 0.9 * img_area:
                continue
            support = _edge_support(edges, quad)
            score = _score(qarea / img_area, quad, support) * penalty
            candidates.append((score, quad, method))

    for quad in _line_quads(edges_thin):
        qarea = cv2.contourArea(quad)
        if qarea < min_area_frac * img_area or qarea > 0.9 * img_area:
            continue
        score = _score(qarea / img_area, quad, _edge_support(edges, quad))
        candidates.append((score, quad, "hough_lines"))

    if not candidates:
        return None
    score, quad, method = max(candidates, key=lambda c: c[0])
    corners = order_corners(quad / scale)
    corners = _refine_corners(img, corners)
    return QuadResult(corners=corners, method=method, score=float(score))


def _refine_corners(img: np.ndarray, corners: np.ndarray, win: int = 7) -> np.ndarray:
    """Sub-pixel refinement of each corner on the full-res grey image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    try:
        refined = cv2.cornerSubPix(gray, pts, (win, win), (-1, -1), crit).reshape(4, 2)
    except cv2.error:
        return corners
    # Only accept small moves; cornerSubPix can jump to a nearby text corner.
    moved = np.linalg.norm(refined - corners, axis=1)
    return np.where(moved[:, None] < win, refined, corners).astype(np.float32)


def draw_quad(img: np.ndarray, corners: np.ndarray, color=(0, 255, 0)) -> np.ndarray:
    out = img.copy()
    t = max(2, int(round(max(img.shape[:2]) / 400)))
    cv2.polylines(out, [corners.astype(np.int32).reshape(-1, 1, 2)], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners.astype(int)):
        cv2.circle(out, (x, y), 3 * t, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(out, "TL TR BR BL".split()[i], (x + 4 * t, y - 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 0, 255), t, cv2.LINE_AA)
    return out
