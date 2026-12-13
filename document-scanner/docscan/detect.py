"""Find the 4 corners of a document / ID card in a photo.

Two detectors, both purely classical:

* ``contour`` (brief's main pipeline): Canny edges -> contours ->
  approxPolyDP, keep the largest convex quadrilateral.
* ``hough`` (brief's stretch goal): Canny edges -> HoughLines -> split lines
  into two orientation families -> intersect pairs of lines to form candidate
  quads -> keep the quad whose four sides are best supported by edge pixels.
  This survives occluded corners (a thumb holding the card) and broken
  contours, where the contour method fails.

``auto`` accepts a confident contour result, otherwise runs Hough too and keeps
whichever quad scores higher.
All work happens on a downscaled copy; corners are returned in full-resolution
pixel coordinates, ordered TL, TR, BR, BL.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import order_corners

WORK_DIM = 800  # long side of the working image


@dataclass
class Detection:
    corners: np.ndarray | None
    method: str
    score: float = 0.0
    debug: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.corners is not None


# --------------------------------------------------------------------------- helpers

def _resize(image: np.ndarray, max_dim: int = WORK_DIM):
    h, w = image.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1:
        return image.copy(), 1.0
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), scale


def _canny_auto(gray: np.ndarray, sigma: float, gain: float = 1.0) -> np.ndarray:
    """Canny with thresholds taken from the image's own gradient statistics.

    Thresholds from the median *intensity* (the usual trick) are far too high
    for a white page on a light desk, where the border gradient is faint. Here
    the high threshold is a high percentile of the Sobel gradient magnitude, so
    the strongest few percent of edges always survive whatever the contrast.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    hi = float(np.clip(np.percentile(mag, 97) * gain, 15, 400))
    return cv2.Canny(gray, (1 - sigma) * hi * 0.5, hi, L2gradient=True)


def edge_map(image: np.ndarray, sigma: float = 0.33, dilate: bool = True, gain: float = 1.0) -> np.ndarray:
    """Blur -> Canny (auto thresholds from the median) on luminance AND colour channels.

    Running Canny on the Lab a/b channels too catches page or card borders that
    differ from the background in hue but not in brightness (e.g. a dark-blue
    card header on a dark-green desk), which a grayscale-only Canny misses.
    """
    chans = [image] if image.ndim == 2 else list(cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)))
    edges = None
    for i, ch in enumerate(chans):
        # A morphological close removes small text strokes so the page reads as one blob.
        ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        ch = cv2.GaussianBlur(ch, (5, 5), 0)
        if i == 0:
            e = _canny_auto(ch, sigma, gain)
        else:  # a/b: fixed gain + fixed thresholds, so flat chroma doesn't turn into noise
            ch = cv2.convertScaleAbs(ch.astype(np.int16) - 128, alpha=3.0)
            e = cv2.Canny(ch, 40, 100)
        edges = e if edges is None else cv2.bitwise_or(edges, e)
    return cv2.dilate(edges, np.ones((3, 3), np.uint8)) if dilate else edges


def perimeter_support(edges: np.ndarray, quad: np.ndarray, samples: int = 400,
                      per_side: bool = False):
    """Fraction of points along the quad's perimeter that land on an edge pixel.

    With per_side=True returns the 4 per-side fractions instead of the total.
    """
    h, w = edges.shape
    quad = np.asarray(quad, dtype=np.float64)
    n = samples // 4
    fracs = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        pts = np.round(a + t * (b - a)).astype(int)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        hits = edges[pts[inside, 1], pts[inside, 0]] > 0
        fracs.append(float(hits.sum()) / n)
    return np.array(fracs) if per_side else float(np.mean(fracs))


def corner_support(edges: np.ndarray, quad: np.ndarray, frac: float = 0.2, samples: int = 40) -> np.ndarray:
    """Edge support near each corner: the weaker of the two side segments (the
    `frac` of each side) that meet at it. A quad stretched onto a far-away desk
    or table edge has well-supported long sides but nothing near its false
    corners; a thumb over one corner kills only that one corner.
    """
    h, w = edges.shape
    quad = np.asarray(quad, dtype=np.float64)
    out = np.zeros(4)
    t = np.linspace(0, frac, samples)[:, None]
    for i in range(4):
        c, prev, nxt = quad[i], quad[i - 1], quad[(i + 1) % 4]
        seg = []
        for other in (prev, nxt):
            pts = np.round(c + t * (other - c)).astype(int)
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
            seg.append((edges[pts[inside, 1], pts[inside, 0]] > 0).sum() / len(pts))
        out[i] = min(seg)
    return out


def quad_score(edges: np.ndarray, quad: np.ndarray, img_area: float) -> tuple[float, float, float]:
    """Score a candidate: (score, mean support, weakest-side support).

    score = mean support x sqrt(area fraction): prefers the largest quad that is
    well backed by edges. Callers also require a minimum weakest-side support,
    which stops large quads built from unrelated background lines (desk edges,
    a pen) from winning: every side of a real page must be backed by edges,
    though rounded corners or a thumb may cut a side short.
    """
    sides = perimeter_support(edges, quad, per_side=True)
    area = cv2.contourArea(np.asarray(quad, np.float32)) / img_area
    return float(sides.mean() * np.sqrt(area)), float(sides.mean()), float(sides.min())


def _valid_quad(quad: np.ndarray, img_area: float, min_area_frac: float) -> bool:
    q = order_corners(quad).astype(np.float32)
    area = cv2.contourArea(q)
    if area < min_area_frac * img_area:
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    # reject very sharp/flat angles (not a perspective view of a rectangle)
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if abs(cosang) > 0.8:  # angle outside ~37..143 degrees
            return False
    return True


# --------------------------------------------------------------------------- contour

def detect_contour(image: np.ndarray, min_area_frac: float = 0.05, gain: float = 1.0) -> Detection:
    small, scale = _resize(image)
    edges = edge_map(small, gain=gain)
    img_area = small.shape[0] * small.shape[1]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
    best, best_score = None, 0.0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                break
        else:
            continue
        quad = approx.reshape(4, 2).astype(np.float32)
        if not _valid_quad(quad, img_area, min_area_frac):
            continue
        score, support, weakest = quad_score(edges, order_corners(quad), img_area)
        if support > 0.6 and weakest > 0.4 and score > best_score:
            best, best_score, best_sides = quad, score, (support, weakest)
    if best is None:
        return Detection(None, "contour", debug={"edges": edges})
    corners = order_corners(_refine(small, best) / scale)
    return Detection(corners, "contour", best_score,
                     {"edges": edges, "support": best_sides[0], "weakest": best_sides[1]})


# --------------------------------------------------------------------------- hough

def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def _merge_lines(lines, rho_tol, theta_tol):
    """Greedy non-maximum suppression: HoughLines returns lines sorted by votes."""
    kept = []
    for rho, theta in lines:
        dup = False
        for r, t in kept:
            dt = abs(theta - t)
            if dt < theta_tol and abs(rho - r) < rho_tol:
                dup = True
            elif abs(dt - np.pi) < theta_tol and abs(rho + r) < rho_tol:  # same line, flipped normal
                dup = True
            if dup:
                break
        if not dup:
            kept.append((rho, theta))
    return kept


def detect_hough(image: np.ndarray, min_area_frac: float = 0.05, max_lines: int = 10,
                 gain: float = 1.0) -> Detection:
    small, scale = _resize(image)
    edges = edge_map(small, gain=gain)
    h, w = edges.shape
    img_area = h * w
    thin = edge_map(small, dilate=False, gain=gain)  # 1-px edges for voting, dilated ones for scoring
    raw = cv2.HoughLines(thin, 1, np.pi / 180, threshold=int(0.12 * min(h, w)))
    if raw is None or len(raw) < 4:
        return Detection(None, "hough", debug={"edges": edges})
    lines = _merge_lines([tuple(l[0]) for l in raw[:200]], rho_tol=0.03 * max(h, w),
                         theta_tol=np.deg2rad(6))

    # Split into two orientation families using the doubled angle (so 0 and pi coincide).
    ang = np.array([t for _, t in lines])
    feats = np.c_[np.cos(2 * ang), np.sin(2 * ang)].astype(np.float32)
    if len(lines) < 4:
        return Detection(None, "hough", debug={"edges": edges})
    _, labels, _ = cv2.kmeans(feats, 2, None,
                              (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3),
                              5, cv2.KMEANS_PP_CENTERS)
    fam = [[l for l, k in zip(lines, labels.ravel()) if k == i][:max_lines] for i in (0, 1)]
    if len(fam[0]) < 2 or len(fam[1]) < 2:
        return Detection(None, "hough", debug={"edges": edges, "lines": lines})

    margin = 0.25 * max(h, w)  # corners may sit slightly outside the frame
    best, best_score = None, 0.0
    for a1, a2 in itertools.combinations(fam[0], 2):
        for b1, b2 in itertools.combinations(fam[1], 2):
            pts = [_intersect(a, b) for a in (a1, a2) for b in (b1, b2)]
            if any(p is None for p in pts):
                continue
            pts = np.array(pts, dtype=np.float32)
            if (pts[:, 0] < -margin).any() or (pts[:, 0] > w + margin).any() \
                    or (pts[:, 1] < -margin).any() or (pts[:, 1] > h + margin).any():
                continue
            quad = order_corners(pts)
            if not _valid_quad(quad, img_area, min_area_frac):
                continue
            score, support, weakest = quad_score(edges, quad, img_area)
            if support > 0.5 and weakest > 0.5 and score > best_score \
                    and np.sort(corner_support(edges, quad))[1] > 0.4:  # >= 3 corners backed
                best, best_score = quad, score
    if best is None:
        return Detection(None, "hough", debug={"edges": edges, "lines": lines})
    return Detection(order_corners(best / scale), "hough", best_score,
                     {"edges": edges, "lines": lines, "scale": scale})


# --------------------------------------------------------------------------- refinement

def _refine(small: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Sub-pixel corner refinement on the working image (keeps points if it drifts)."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    pts = quad.reshape(-1, 1, 2).astype(np.float32).copy()
    h, w = gray.shape
    if (pts[..., 0] < 6).any() or (pts[..., 0] > w - 7).any() or \
            (pts[..., 1] < 6).any() or (pts[..., 1] > h - 7).any():
        return quad
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), crit).reshape(4, 2)
    if np.abs(refined - quad).max() > 4:
        return quad
    return refined


# --------------------------------------------------------------------------- public

def _detect_once(image, method, min_area_frac, gain) -> Detection:
    if method == "contour":
        return detect_contour(image, min_area_frac, gain)
    if method == "hough":
        return detect_hough(image, min_area_frac, gain=gain)
    # auto: a contour quad whose 4 sides are all strongly backed by edges is accepted
    # straight away: it is the more precise detector, and Hough tends to grow quads
    # onto desk edges. Otherwise run Hough too and keep the better quad_score.
    det = detect_contour(image, min_area_frac, gain)
    if det.ok and det.debug["support"] > 0.8 and det.debug["weakest"] > 0.65:
        return det
    hough = detect_hough(image, min_area_frac, gain=gain)
    if hough.ok and (not det.ok or hough.score > det.score):
        return hough
    return det


def detect_corners(image: np.ndarray, method: str = "auto", min_area_frac: float = 0.05,
                   gains: tuple[float, ...] = (1.0, 0.4)) -> Detection:
    """Detect the page/card quadrilateral. method: auto | contour | hough.

    If nothing is found, retry with a more sensitive edge detector (lower Canny
    thresholds, `gains`): on a cluttered desk the mug, mouse and cables set the
    gradient statistics and a white page's faint border falls below them.
    """
    if method not in ("auto", "contour", "hough"):
        raise ValueError(f"unknown method {method!r}")
    det = None
    for g in gains:
        det = _detect_once(image, method, min_area_frac, g)
        if det.ok:
            det.debug["gain"] = g
            return det
    return det
