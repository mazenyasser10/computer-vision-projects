"""Turn a density map into people per square metre, safety levels and a heat-map overlay.

Thresholds follow common crowd-safety guidance (e.g. Fruin's level of service and
G. Keith Still's crowd-science notes): below about 2 people/m² a crowd can move
freely, 2 to 4 people/m² is restricted and needs watching, and above about 4 to
5 people/m² in a moving crowd the risk of crushing rises sharply. The exact
numbers are configurable; the defaults are a starting point, not an official limit.

Converting pixels to metres needs a ground-scale calibration. For an elevated
camera the scale changes with image row, so we take pixels-per-metre at the top
and at the bottom of the frame and interpolate linearly between them.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SAFE, CAUTION, OVERCROWDED = 0, 1, 2
LEVEL_NAMES = {SAFE: "SAFE", CAUTION: "CAUTION", OVERCROWDED: "OVERCROWDED"}
LEVEL_BGR = {SAFE: (80, 175, 76), CAUTION: (0, 176, 255), OVERCROWDED: (40, 40, 230)}


@dataclass
class SafetyConfig:
    px_per_m_top: float = 25.0      # placeholder for an elevated view; calibrate per camera
    px_per_m_bottom: float = 50.0
    caution_ppm2: float = 2.0       # people per square metre
    overcrowded_ppm2: float = 4.0
    smooth_m: float = 1.5           # smoothing window, in metres, before thresholding
    crowd_min_ppm2: float = 0.3     # below this a pixel is "no crowd"
    alert_area_frac: float = 0.05   # overall level = worst level covering this share of the frame
    calibrated: bool = False


@dataclass
class SafetyReport:
    count: float
    ppm2: np.ndarray            # people per m², same size as the image
    levels: np.ndarray          # 0/1/2 per pixel (-1 where there is no crowd)
    overall: int
    frac: dict                  # share of the frame at each level
    peak_ppm2: float


def px_per_m_map(h: int, w: int, cfg: SafetyConfig) -> np.ndarray:
    rows = np.linspace(cfg.px_per_m_top, cfg.px_per_m_bottom, h, dtype=np.float32)
    return np.repeat(rows[:, None], w, axis=1)


def analyse(density: np.ndarray, cfg: SafetyConfig = SafetyConfig()) -> SafetyReport:
    h, w = density.shape
    ppm = px_per_m_map(h, w, cfg)
    sigma = max(2.0, cfg.smooth_m * float(ppm.mean()) / 2.0)
    smooth = cv2.GaussianBlur(density.astype(np.float32), (0, 0), sigma)
    ppm2 = smooth * ppm ** 2  # people/px  *  px²/m²
    levels = np.full((h, w), -1, np.int8)
    crowd = ppm2 >= cfg.crowd_min_ppm2
    levels[crowd] = SAFE
    levels[ppm2 >= cfg.caution_ppm2] = CAUTION
    levels[ppm2 >= cfg.overcrowded_ppm2] = OVERCROWDED
    n = h * w  # shares are of the whole frame, so a few dense spots in an empty scene don't dominate
    frac = {LEVEL_NAMES[k]: float((levels == k).sum() / n) for k in (SAFE, CAUTION, OVERCROWDED)}
    overall = SAFE
    if frac["CAUTION"] + frac["OVERCROWDED"] >= cfg.alert_area_frac:
        overall = CAUTION
    if frac["OVERCROWDED"] >= cfg.alert_area_frac:
        overall = OVERCROWDED
    return SafetyReport(float(density.sum()), ppm2, levels, overall, frac, float(ppm2.max()))


def _put(img, text, org, scale, color, thick):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render(img_bgr: np.ndarray, rep: SafetyReport, cfg: SafetyConfig, title: str = "",
           extra_lines: list[str] | None = None) -> np.ndarray:
    """Heat-map overlay + level outlines + status banner + legend."""
    h, w = img_bgr.shape[:2]
    norm = np.clip(rep.ppm2 / (cfg.overcrowded_ppm2 * 1.5), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.where(rep.levels >= 0, 0.30 + 0.30 * norm, 0.0)[:, :, None]
    out = (img_bgr * (1 - alpha) + heat * alpha).astype(np.uint8)
    lw = max(2, w // 400)
    for lvl in (CAUTION, OVERCROWDED):
        mask = (rep.levels >= lvl).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, LEVEL_BGR[lvl], lw, cv2.LINE_AA)

    s = w / 1280
    bh = int(70 * s) + int(26 * s) * len(extra_lines or [])
    band = out[:bh].copy()
    cv2.rectangle(band, (0, 0), (w, bh), (20, 20, 20), -1)
    out[:bh] = cv2.addWeighted(out[:bh], 0.35, band, 0.65, 0)
    status = LEVEL_NAMES[rep.overall]
    _put(out, f"{status}", (int(14 * s), int(44 * s)), 1.3 * s, LEVEL_BGR[rep.overall], max(2, int(3 * s)))
    x_info = int(14 * s) + cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 1.3 * s, max(2, int(3 * s)))[0][0] + int(24 * s)
    info = f"est. count {rep.count:,.0f}   peak {rep.peak_ppm2:.1f} p/m2   " \
           f"caution {100 * rep.frac['CAUTION']:.0f}%  overcrowded {100 * rep.frac['OVERCROWDED']:.0f}%"
    _put(out, info, (x_info, int(30 * s)), 0.6 * s, (255, 255, 255), max(1, int(1.5 * s)))
    calib = "calibrated" if cfg.calibrated else "UNCALIBRATED scale"
    _put(out, f"{title}  [{calib}: {cfg.px_per_m_top:g}-{cfg.px_per_m_bottom:g} px/m]",
         (x_info, int(56 * s)), 0.5 * s, (200, 200, 200), 1)
    for i, line in enumerate(extra_lines or []):
        _put(out, line, (int(14 * s), int((84 + 26 * i) * s)), 0.65 * s, (255, 255, 255), max(1, int(2 * s)))

    # legend, bottom-left
    items = [(SAFE, f"safe < {cfg.caution_ppm2:g}"), (CAUTION, f"caution {cfg.caution_ppm2:g}-{cfg.overcrowded_ppm2:g}"),
             (OVERCROWDED, f"overcrowded > {cfg.overcrowded_ppm2:g} p/m2")]
    y0 = h - int(18 * s) - int(26 * s) * len(items)
    cv2.rectangle(out, (0, y0 - int(10 * s)), (int(330 * s), h), (20, 20, 20), -1)
    for i, (lvl, txt) in enumerate(items):
        y = y0 + int(26 * s) * i
        cv2.rectangle(out, (int(12 * s), y), (int(32 * s), y + int(18 * s)), LEVEL_BGR[lvl], -1)
        _put(out, txt, (int(42 * s), y + int(15 * s)), 0.55 * s, (255, 255, 255), 1)
    return out
