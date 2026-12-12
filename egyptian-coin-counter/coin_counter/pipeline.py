"""Coin detection, denomination binning and total value computation.

Pipeline (as in the CSE381 brief):
    Gaussian blur -> HoughCircles -> radius-based denomination binning
    (calibrated against a reference object) -> total value.
Stretch goal: a colour check (centre vs ring, gold vs silver) to separate
denominations whose diameters are close (e.g. 23 mm 50 PT vs 25 mm 1 EGP).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration, calibrate_with_aruco
from .denominations import EGYPTIAN_COINS, Denomination


@dataclass
class DetectedCoin:
    x: float
    y: float
    radius_px: float
    diameter_mm: float
    denomination: Denomination | None
    color: str  # measured colour class
    size_only_guess: Denomination | None  # what pure size binning would say


@dataclass
class CountResult:
    coins: list[DetectedCoin]
    px_per_mm: float
    counts: dict[str, int] = field(default_factory=dict)
    total_egp: float = 0.0

    def summary(self) -> dict:
        return {
            "num_coins": len(self.coins),
            "counts": self.counts,
            "total_egp": round(self.total_egp, 2),
            "px_per_mm": None if np.isnan(self.px_per_mm) else round(self.px_per_mm, 3),
            "coins": [
                {
                    "x": round(c.x, 1),
                    "y": round(c.y, 1),
                    "diameter_mm": None if np.isnan(c.diameter_mm) else round(c.diameter_mm, 2),
                    "color": c.color,
                    "denomination": c.denomination.name if c.denomination else None,
                }
                for c in self.coins
            ],
        }


class CoinCounter:
    def __init__(
        self,
        denominations=EGYPTIAN_COINS,
        marker_side_mm: float = 40.0,
        use_color: bool = True,
        size_tolerance_mm: float = 1.6,
        saturation_threshold: float = 0.20,
        bimetal_threshold: float = 0.12,
        hough_param1: float = 100,
        hough_param2: float = 30,
        rescale_from_color: bool = True,
        min_edge_support: float = 0.5,
    ):
        self.denominations = sorted(denominations, key=lambda d: d.diameter_mm)
        self.marker_side_mm = marker_side_mm
        self.use_color = use_color
        self.size_tolerance_mm = size_tolerance_mm
        self.saturation_threshold = saturation_threshold
        self.bimetal_threshold = bimetal_threshold
        self.hough_param1 = hough_param1
        self.hough_param2 = hough_param2
        self.rescale_from_color = rescale_from_color
        self.min_edge_support = min_edge_support

    # ------------------------------------------------------------------ public
    def count(self, image_bgr: np.ndarray, px_per_mm: float | None = None, auto_scale: bool = False) -> CountResult:
        """Count coins.

        Scale comes from `px_per_mm` if given, else the ArUco marker. With
        `auto_scale=True` and no marker in frame, the scale is instead taken
        from gold / bimetal coins, whose colour alone names them (needs at
        least one such coin; otherwise coins stay unclassified).
        """
        if px_per_mm is not None:
            calib = Calibration(px_per_mm=px_per_mm)
        else:
            try:
                calib = calibrate_with_aruco(image_bgr, self.marker_side_mm)
            except ValueError:
                if not auto_scale:
                    raise
                calib = None

        if calib is None:
            circles = self.detect_circles_unscaled(image_bgr)
            balanced = self._white_balance(image_bgr, circles)
            colors = [self.measure_color(balanced, x, y, r) for x, y, r in circles]
            px_per_mm = self._color_anchored_scale(circles, colors, None, min_anchors=1)
            if px_per_mm is None:
                coins = [DetectedCoin(x, y, r, float("nan"), None, c, None) for (x, y, r), c in zip(circles, colors)]
                return CountResult(coins, float("nan"), {d.name: 0 for d in self.denominations}, 0.0)
        else:
            circles = self.detect_circles(image_bgr, calib)
            balanced = self._white_balance(image_bgr, circles, calib.reference_polygon)
            colors = [self.measure_color(balanced, x, y, r) if self.use_color else "unknown" for x, y, r in circles]
            px_per_mm = calib.px_per_mm
            if self.use_color and self.rescale_from_color:
                px_per_mm = self._color_anchored_scale(circles, colors, px_per_mm)

        coins = []
        for (x, y, r), color in zip(circles, colors):
            d_mm = 2 * r / px_per_mm
            size_guess = self._bin_by_size(d_mm)
            denom = self._classify(d_mm, color) if self.use_color else size_guess
            coins.append(DetectedCoin(x, y, r, d_mm, denom, color, size_guess))

        counts = Counter(c.denomination.name for c in coins if c.denomination)
        total = sum(c.denomination.value_egp for c in coins if c.denomination)
        ordered = {d.name: counts.get(d.name, 0) for d in self.denominations}
        return CountResult(coins, px_per_mm, ordered, total)

    # --------------------------------------------------------------- detection
    def detect_circles(self, image_bgr: np.ndarray, calib: Calibration) -> list[tuple[float, float, float]]:
        d_min = self.denominations[0].diameter_mm
        d_max = self.denominations[-1].diameter_mm
        r_min = int(0.5 * (d_min - 2 * self.size_tolerance_mm) * calib.px_per_mm)
        r_max = int(np.ceil(0.5 * (d_max + 2 * self.size_tolerance_mm) * calib.px_per_mm))
        return self._hough(image_bgr, r_min, r_max, calib.reference_polygon)

    def detect_circles_unscaled(self, image_bgr: np.ndarray) -> list[tuple[float, float, float]]:
        """Detect coins without a known scale (radius 3%-49% of the short side)."""
        short = min(image_bgr.shape[:2])
        return self._hough(image_bgr, max(5, int(0.03 * short)), int(0.49 * short), None)

    def _hough(self, image_bgr, r_min, r_max, reference_polygon):
        contrast = self.contrast_image(image_bgr, reference_polygon)
        blurred = cv2.GaussianBlur(contrast, (9, 9), 2)

        raw = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=max(1.0, 1.6 * r_min),  # touching coins: centres >= ~2*r_min apart
            param1=self.hough_param1,
            param2=self.hough_param2,
            minRadius=max(1, r_min),
            maxRadius=r_max,
        )
        if raw is None:
            return []

        circles = [tuple(map(float, c)) for c in raw[0]]
        if reference_polygon is not None:
            poly = reference_polygon.astype(np.float32)
            circles = [
                c for c in circles
                if cv2.pointPolygonTest(poly, (c[0], c[1]), True) < -c[2] * 0.5
            ]
        circles = self._suppress_overlaps(circles)
        refined = self._refine_radii(contrast, circles, r_min, r_max)
        refined = [c for c in refined if c[3] >= self.min_edge_support]
        return self._suppress_nested([c[:3] for c in refined])

    @staticmethod
    def contrast_image(image_bgr: np.ndarray, reference_polygon: np.ndarray | None = None) -> np.ndarray:
        """Single-channel image in which coins stand out from the background.

        Plain grayscale fails for silver coins on a light-grey/blue sheet (same
        luminance). Instead use the CIE Lab distance of every pixel from the
        background colour (median of the image, since coins cover well under
        half of it), stretched to 0-255. The printed marker (black/white, far
        from everything) is painted over first so it does not set the stretch.
        """
        lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        bg = np.median(lab.reshape(-1, 3), axis=0)
        if reference_polygon is not None:
            # Grow the marker quad by 70% around its centre to cover the white paper margin.
            centre = reference_polygon.mean(axis=0)
            grown = (centre + 1.7 * (reference_polygon - centre)).astype(np.int32)
            cv2.fillConvexPoly(lab, grown, bg.tolist())
        dist = np.linalg.norm(lab - bg, axis=2)
        hi = np.percentile(dist, 99.5)
        return np.clip(dist * (255.0 / max(hi, 1e-6)), 0, 255).astype(np.uint8)

    @staticmethod
    def _suppress_overlaps(circles):
        """Drop weaker circles that overlap a stronger one by > 1/3 radius.

        HoughCircles returns circles sorted by accumulator votes, so the first
        one kept wins. Real coins on a table never overlap much.
        """
        kept = []
        for c in circles:
            if all(np.hypot(c[0] - k[0], c[1] - k[1]) > 0.66 * (c[2] + k[2]) for k in kept):
                kept.append(c)
        return kept

    @staticmethod
    def _suppress_nested(circles):
        """Drop circles that sit mostly on top of a larger circle.

        Coin relief (digits, portraits, the inner ring of a 1 EGP) produces
        small circles inside real coins; coins on a table never nest.
        """
        kept = []
        for c in sorted(circles, key=lambda c: -c[2]):
            # Touching coins have centre distance ~ k_r + c_r; anything much
            # closer means the smaller circle sits mostly on the larger coin.
            if all(np.hypot(c[0] - k[0], c[1] - k[1]) > k[2] + 0.3 * c[2] for k in kept):
                kept.append(c)
        return kept

    @staticmethod
    def _refine_radii(contrast, circles, r_min, r_max):
        """Refine each Hough circle with a sub-pixel edge fit.

        Hough radii are quantised to 1 px and biased by blur, while separating
        10 PT (19 mm) from 25 PT (21 mm) needs well under 1 mm accuracy. Along
        72 rays from the Hough centre we take the outermost strong edge on the
        background-contrast image (inner rim / bimetal / relief edges lie
        inside it), then fit a circle to those points by least squares,
        dropping outliers (rays that hit a touching neighbour or a shadow).
        """
        grad = cv2.morphologyEx(cv2.GaussianBlur(contrast, (3, 3), 0), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        grad = grad.astype(np.float32)
        h, w = contrast.shape
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        out = []
        for x, y, r in circles:
            radii = np.arange(max(r_min * 0.9, 0.8 * r), min(r_max * 1.05, 1.2 * r) + 1, 0.5)
            xs = x + np.outer(radii, np.cos(angles))
            ys = y + np.outer(radii, np.sin(angles))
            valid = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
            prof = cv2.remap(grad, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
            prof[~valid] = 0
            pts = []
            for k in range(len(angles)):
                col = prof[:, k]
                top = col.max()
                if top <= 0:
                    continue
                strong = np.where(col >= 0.6 * top)[0]
                # Outermost run of strong samples -> its centre.
                i = strong[-1]
                j = i
                while j - 1 >= 0 and col[j - 1] >= 0.6 * top:
                    j -= 1
                rr = radii[j:i + 1].mean()
                pts.append((x + rr * np.cos(angles[k]), y + rr * np.sin(angles[k])))
            fit = _fit_circle_trimmed(np.array(pts)) if len(pts) >= 12 else None
            if fit is None or np.hypot(fit[0] - x, fit[1] - y) > 0.3 * r:
                out.append((x, y, r, 0.0))
                continue
            # Edge support: share of all rays whose outer edge lies on the fitted circle.
            pts = np.array(pts)
            resid = np.abs(np.hypot(pts[:, 0] - fit[0], pts[:, 1] - fit[1]) - fit[2])
            support = float((resid <= max(2.0, 0.04 * fit[2])).sum()) / len(angles)
            out.append((*fit, support))
        return out

    # ------------------------------------------------------------------ colour
    @staticmethod
    def _white_balance(image_bgr, circles, reference_polygon=None):
        """Make neutral things neutral before judging gold vs silver.

        If the printed marker is in frame, its white paper margin is a known
        neutral reference. Otherwise fall back to grey-world on the background
        (which assumes the background itself is roughly neutral).
        """
        mask = np.zeros(image_bgr.shape[:2], np.uint8)
        if reference_polygon is not None:
            centre = reference_polygon.mean(axis=0)
            outer = (centre + 1.30 * (reference_polygon - centre)).astype(np.int32)
            inner = (centre + 1.08 * (reference_polygon - centre)).astype(np.int32)
            cv2.fillConvexPoly(mask, outer, 1)
            cv2.fillConvexPoly(mask, inner, 0)
        else:
            mask[:] = 1
            for x, y, r in circles:
                cv2.circle(mask, (int(x), int(y)), int(r * 1.1), 0, -1)
        ref = image_bgr[mask.astype(bool)].astype(np.float32)
        if len(ref) < 50:
            return image_bgr
        means = np.median(ref, axis=0)
        gain = means.mean() / np.maximum(means, 1)
        return np.clip(image_bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def measure_color(self, image_bgr, x, y, r) -> str:
        """Classify a coin as 'silver', 'gold' or 'bimetal' from HSV saturation.

        Centre disc (0-0.45 r) vs ring band (0.70-0.90 r). Brass is saturated
        yellow; nickel/steel is unsaturated. A bimetallic coin has one of each.
        """
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        h, w = hsv.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx - x, yy - y)
        centre = dist <= 0.45 * r
        ring = (dist >= 0.70 * r) & (dist <= 0.90 * r)
        if centre.sum() < 5 or ring.sum() < 5:
            return "unknown"
        s_centre = np.median(hsv[..., 1][centre]) / 255
        s_ring = np.median(hsv[..., 1][ring]) / 255
        if abs(s_centre - s_ring) >= self.bimetal_threshold and max(s_centre, s_ring) >= self.saturation_threshold:
            return "bimetal"
        return "gold" if (s_centre + s_ring) / 2 >= self.saturation_threshold else "silver"

    # ---------------------------------------------------------- classification
    def _bin_by_size(self, d_mm: float) -> Denomination | None:
        best = min(self.denominations, key=lambda d: abs(d.diameter_mm - d_mm))
        return best if abs(best.diameter_mm - d_mm) <= self.size_tolerance_mm else None

    def _color_anchored_scale(self, circles, colors, px_per_mm: float | None, min_anchors: int = 2) -> float | None:
        """Correct the marker scale using coins whose colour alone names them.

        If only one denomination is gold and only one is bimetallic, those
        coins are identified without size, so their known diameters act as
        extra in-frame references. A wrongly printed marker or a tilted camera
        shows up as a consistent ratio; take the median over >= 2 such coins
        and only trust it when it is within 10% of the marker scale.
        """
        unique = {}
        for c in {d.color for d in self.denominations}:
            ds = [d for d in self.denominations if d.color == c]
            if len(ds) == 1 and c != "silver":
                unique[c] = ds[0]
        ratios = [
            (2 * r) / unique[col].diameter_mm
            for (x, y, r), col in zip(circles, colors) if col in unique
        ]
        if len(ratios) < min_anchors:
            return px_per_mm
        est = float(np.median(ratios))
        if px_per_mm is None:
            return est
        return est if abs(est / px_per_mm - 1) <= 0.10 else px_per_mm

    def _classify(self, d_mm: float, color: str) -> Denomination | None:
        """Nearest diameter, but prefer a denomination whose colour matches.

        A colour match within tolerance beats a closer size match with the
        wrong colour. Falls back to size only when the colour is unknown or
        nothing of that colour fits.
        """
        in_tol = [d for d in self.denominations if abs(d.diameter_mm - d_mm) <= self.size_tolerance_mm]
        if not in_tol:
            return None
        matching = [d for d in in_tol if d.color == color]
        pool = matching or in_tol
        return min(pool, key=lambda d: abs(d.diameter_mm - d_mm))


def _fit_circle_trimmed(pts: np.ndarray, iters: int = 6, keep: float = 0.7):
    """Algebraic (Kasa) circle fit, refitting on the best `keep` fraction of points."""
    use = pts
    fit = None
    for _ in range(iters):
        A = np.column_stack([2 * use[:, 0], 2 * use[:, 1], np.ones(len(use))])
        b = (use ** 2).sum(axis=1)
        (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
        r2 = c + cx ** 2 + cy ** 2
        if r2 <= 0:
            return fit
        fit = (float(cx), float(cy), float(np.sqrt(r2)))
        resid = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - fit[2])
        use = pts[resid <= np.quantile(resid, keep)]
        if len(use) < 8:
            break
    return fit


def annotate(image_bgr: np.ndarray, result: CountResult) -> np.ndarray:
    palette = {"10 PT": (200, 120, 0), "25 PT": (60, 180, 60), "50 PT": (0, 200, 255), "1 EGP": (0, 0, 255)}
    out = image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for c in result.coins:
        name = c.denomination.name if c.denomination else "?"
        col = palette.get(name, (255, 0, 255))
        thick = max(2, int(c.radius_px / 20))
        cv2.circle(out, (int(c.x), int(c.y)), int(c.radius_px), col, thick, cv2.LINE_AA)
        scale = c.radius_px / 45
        (tw, th), _ = cv2.getTextSize(name, font, scale, thick)
        org = (int(c.x - tw / 2), int(c.y + th / 2))
        cv2.putText(out, name, org, font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(out, name, org, font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    lines = [f"{k}: {v}" for k, v in result.counts.items()] + [f"Total: {result.total_egp:.2f} EGP"]
    scale = max(0.6, image_bgr.shape[1] / 1400)
    lh = int(32 * scale)
    x0 = image_bgr.shape[1] - int(260 * scale)
    cv2.rectangle(out, (x0 - 10, 5), (image_bgr.shape[1] - 5, 15 + lh * len(lines)), (30, 30, 30), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (x0, 5 + lh * (i + 1)), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out
