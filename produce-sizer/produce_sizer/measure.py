"""Metric shape measurements of one segmented item on the plane.

All inputs are in *rectified* pixels; px_per_mm and the rectified origin
convert them to plane millimetres.

Height (parallax) correction
----------------------------
The segmented outline is the object's silhouette as seen from the camera,
*projected onto the table*. A fruit's widest outline sits at some height h
above the table, so its projection is magnified about the camera's foot
point P by D / (D - h), where D is the camera height. With a calibrated
camera the reference marker gives D, and for roughly round cross-sections
h ~= true_width / 2, which gives the closed form

    h = W_meas * D / (2 D + W_meas)

and every length is scaled by (D - h) / D. Without calibration (pure
homography) no correction is applied and sizes are over-estimated by about
W / (2 D) (e.g. ~5 % for a 60 mm tomato shot from 60 cm).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Measurement:
    id: int
    centroid_x_mm: float
    centroid_y_mm: float
    area_mm2: float
    perimeter_mm: float
    equiv_diameter_mm: float
    length_mm: float          # max Feret (caliper) diameter
    width_mm: float           # min Feret diameter
    ellipse_major_mm: float
    ellipse_minor_mm: float
    aspect_ratio: float       # length / width
    circularity: float        # 4 pi A / P^2 (1 = circle)
    est_volume_cm3: float     # ellipsoid of revolution (assumes thickness ~= width)
    est_height_mm: float      # assumed height of the silhouette above the table
    height_scale: float       # (D - h) / D applied to all lengths (1 = none)

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def feret_diameters(pts: np.ndarray) -> tuple[float, float, float]:
    """(max Feret, min Feret, angle of max Feret in degrees) of a point set."""
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        d = float(np.ptp(hull, axis=0).max()) if len(hull) else 0.0
        return d, 0.0, 0.0
    diff = hull[:, None, :] - hull[None, :, :]
    d2 = (diff ** 2).sum(-1)
    i, j = np.unravel_index(np.argmax(d2), d2.shape)
    dmax = float(np.sqrt(d2[i, j]))
    ang = float(np.degrees(np.arctan2(*(hull[j] - hull[i])[::-1])))
    # min width: for each hull edge, the max distance of hull points to it
    e = np.roll(hull, -1, axis=0) - hull
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    proj = hull @ n.T                     # (points, edges)
    widths = proj.max(axis=0) - proj.min(axis=0)
    return dmax, float(widths.min()), ang


def measure_mask(
    mask: np.ndarray,
    item_id: int,
    px_per_mm: float,
    origin_mm: tuple[float, float],
    camera_height_mm: float | None = None,
    camera_xy_mm: np.ndarray | None = None,
    height_model: str = "round",
) -> tuple[Measurement, np.ndarray]:
    """Measure one item. Returns (Measurement, contour in plane mm, corrected)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    # pixel centres -> plane mm. Use sub-pixel boundary: contour pixels are the
    # outermost foreground pixels, so their centres lie ~0.5 px inside the edge;
    # area uses the pixel count which is unbiased.
    pts_mm = (cnt.reshape(-1, 2).astype(np.float64) + 0.5) / px_per_mm + np.array(origin_mm)

    area = float((mask > 0).sum()) / px_per_mm ** 2
    perim = float(cv2.arcLength(cnt, True)) / px_per_mm
    lmax, wmin, _ = feret_diameters(pts_mm)
    # boundary pixel-centre bias: add one pixel to calipers
    lmax += 1.0 / px_per_mm
    wmin += 1.0 / px_per_mm
    if len(cnt) >= 5:
        (_, _), (ea, eb), _ = cv2.fitEllipse(pts_mm.astype(np.float32))
        emaj, emin = max(ea, eb), min(ea, eb)
    else:
        emaj = emin = lmax
    m = cv2.moments(mask, binaryImage=True)
    cx = m["m10"] / m["m00"] / px_per_mm + origin_mm[0]
    cy = m["m01"] / m["m00"] / px_per_mm + origin_mm[1]

    # --- parallax / height correction -------------------------------------
    s, h = 1.0, 0.0
    if camera_height_mm and height_model != "none":
        D = camera_height_mm
        if height_model == "round":
            h = wmin * D / (2 * D + wmin)
        elif height_model.startswith("fixed:"):
            h = float(height_model.split(":", 1)[1])
        else:
            raise ValueError(f"unknown height model {height_model!r}")
        s = (D - h) / D
    if s != 1.0:
        P = np.asarray(camera_xy_mm if camera_xy_mm is not None else [cx, cy], np.float64)
        pts_mm = P + (pts_mm - P) * s
        cx, cy = (P + (np.array([cx, cy]) - P) * s).tolist()
        area *= s * s
        perim *= s
        lmax *= s
        wmin *= s
        emaj *= s
        emin *= s

    eqd = float(np.sqrt(4 * area / np.pi))
    vol_mm3 = np.pi / 6.0 * lmax * wmin * wmin
    meas = Measurement(
        id=item_id,
        centroid_x_mm=float(cx), centroid_y_mm=float(cy),
        area_mm2=area, perimeter_mm=perim, equiv_diameter_mm=eqd,
        length_mm=lmax, width_mm=wmin,
        ellipse_major_mm=float(emaj), ellipse_minor_mm=float(emin),
        aspect_ratio=lmax / wmin if wmin > 0 else float("nan"),
        circularity=float(4 * np.pi * area / perim ** 2) if perim > 0 else 0.0,
        est_volume_cm3=float(vol_mm3 / 1000.0),
        est_height_mm=float(h), height_scale=float(s),
    )
    return meas, pts_mm
