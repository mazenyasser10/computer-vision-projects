"""End-to-end: photo -> per-item real-world size (+ grade)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import grading
from .calibration import CameraModel
from .measure import measure_mask
from .reference import (PlaneReference, aruco_reference, build_reference, order_corners,
                        scale_line_reference)
from .segmentation import segment


@dataclass
class SizerConfig:
    marker_mm: float = 50.0            # printed ArUco black-square side length
    marker_id: int | None = None       # None = largest detected marker
    ref_corners: np.ndarray | None = None   # 4x2 image px (original photo) for a card/rectangle
    ref_size_mm: tuple[float, float] | None = None  # (w, h) of that rectangle
    scale_line: tuple[float, float, float, float, float] | None = None  # x1,y1,x2,y2,mm (ruler)
    px_per_mm: float | None = None     # rectified resolution; None = auto
    max_extent_mm: float = 400.0       # half-size of the measured area around the reference
    channel: str = "auto"
    min_area_mm2: float = 50.0
    morph_mm: float = 1.5
    split_touching: bool = False
    min_item_mm: float = 15.0
    grabcut: bool = False
    height_model: str = "round"        # round | none | fixed:<mm>
    white_balance: bool = True
    profile: str = "generic"
    grader: dict | None = None         # learned nearest-centroid model


@dataclass
class SizerResult:
    items: list[dict]
    reference: PlaneReference
    rectified: np.ndarray
    annotated: np.ndarray
    annotated_rectified: np.ndarray
    px_per_mm: float
    info: dict = field(default_factory=dict)


def _rectify_frame(ref: PlaneReference, img_shape, cfg: SizerConfig):
    """Choose the plane-mm window and resolution of the top-down image."""
    h, w = img_shape[:2]
    # sample the photo border and map it to the plane (skip points past the horizon)
    t = np.linspace(0, 1, 50)
    border = np.concatenate([
        np.stack([t * (w - 1), np.zeros_like(t)], 1),
        np.stack([np.full_like(t, w - 1), t * (h - 1)], 1),
        np.stack([t * (w - 1), np.full_like(t, h - 1)], 1),
        np.stack([np.zeros_like(t), t * (h - 1)], 1),
    ])
    hom = np.hstack([border, np.ones((len(border), 1))]) @ ref.H.T
    ok = hom[:, 2] > 1e-9
    pts = hom[ok, :2] / hom[ok, 2:3]
    c = ref.extra.get("anchor_plane_pts", ref.plane_pts).mean(0)
    lo = np.maximum(pts.min(0), c - cfg.max_extent_mm)
    hi = np.minimum(pts.max(0), c + cfg.max_extent_mm)

    if cfg.px_per_mm:
        ppm = cfg.px_per_mm
    else:
        # keep roughly the native resolution at the reference
        side_px = np.mean(np.linalg.norm(np.roll(ref.image_pts, -1, 0) - ref.image_pts, axis=1))
        # (for a scale-line reference image_pts is an L x L square, same formula)
        side_mm = np.mean(np.linalg.norm(np.roll(ref.plane_pts, -1, 0) - ref.plane_pts, axis=1))
        ppm = float(np.clip(side_px / side_mm, 2.0, 20.0))
    span = hi - lo
    ppm = min(ppm, 4000.0 / max(span.max(), 1e-6))
    size = (int(np.ceil(span[0] * ppm)), int(np.ceil(span[1] * ppm)))
    # rectified px = S * (plane_mm - lo)  -> M maps image px -> rectified px
    S = np.array([[ppm, 0, -lo[0] * ppm], [0, ppm, -lo[1] * ppm], [0, 0, 1]], np.float64)
    return S @ ref.H, size, ppm, (float(lo[0]), float(lo[1]))


def _white_balance(rect: np.ndarray, valid: np.ndarray, ref: PlaneReference, ppm, origin):
    """Use the white quiet zone around the reference as a white target."""
    pp = ref.plane_pts
    c = pp.mean(0)
    def box(scale):
        q = (pp - c) * scale + c
        return ((q - np.array(origin)) * ppm).astype(np.int32)
    ring = np.zeros(rect.shape[:2], np.uint8)
    # printed marker has a 12.5 % white margin per side -> quiet zone spans
    # scale 1.0 .. 1.25 of the black square; sample its middle part
    cv2.fillConvexPoly(ring, box(1.20), 255)
    cv2.fillConvexPoly(ring, box(1.07), 0)
    ring &= valid
    px = rect[ring > 0].reshape(-1, 3).astype(np.float64)
    if len(px) < 50:
        return rect, None
    bright = px[px.sum(1) > np.percentile(px.sum(1), 50)]
    mean = bright.mean(0)
    if mean.min() < 60:  # not a white target (e.g. no quiet zone) -> skip
        return rect, None
    gains = mean.mean() / mean
    out = np.clip(rect.astype(np.float64) * gains, 0, 255).astype(np.uint8)
    return out, gains.tolist()


def measure_photo(img: np.ndarray, camera: CameraModel | None, cfg: SizerConfig) -> SizerResult:
    info: dict = {}
    h, w = img.shape[:2]
    cam = camera.scaled_to(w, h) if camera is not None else None
    if cam is not None:
        und = cv2.undistort(img, cam.K, cam.dist)
    else:
        und = img
        info["warning"] = ("No camera calibration: lens distortion is not removed and "
                           "no height correction is possible (sizes biased high).")

    # --- reference ----------------------------------------------------------
    if cfg.scale_line is not None:
        x1, y1, x2, y2, mm = cfg.scale_line
        pts = np.array([[x1, y1], [x2, y2]], np.float64).reshape(-1, 1, 2)
        if cam is not None:
            pts = cv2.undistortPoints(pts, cam.K, cam.dist, P=cam.K)
        pts = pts.reshape(2, 2)
        ref = scale_line_reference(pts[0], pts[1], mm)
        info["scale_warning"] = ("Scale-only (ruler) reference: perspective is not corrected, "
                                 "so the photo must be taken straight down.")
    elif cfg.ref_corners is not None:
        corners = np.asarray(cfg.ref_corners, np.float64).reshape(-1, 1, 2)
        if cam is not None:
            corners = cv2.undistortPoints(corners, cam.K, cam.dist, P=cam.K)
        w_mm, h_mm = cfg.ref_size_mm
        ref = build_reference(order_corners(corners.reshape(4, 2)), w_mm, h_mm, cam, kind="rectangle")
    else:
        gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        ref = aruco_reference(gray, cfg.marker_mm, cam, cfg.marker_id)
        if ref is None:
            raise RuntimeError("Reference ArUco marker not found (DICT_4X4_50). "
                               "Use --ref-corners for a card/ruler-box reference instead.")
    info["reference"] = {
        "kind": ref.kind, "camera_height_mm": ref.camera_height_mm,
        "tilt_deg": ref.tilt_deg, "reproj_px": ref.reproj_px,
    }
    if ref.tilt_deg is not None and ref.tilt_deg > 30:
        info["tilt_warning"] = (f"Camera is tilted {ref.tilt_deg:.0f} deg from straight-down; "
                                "silhouette-based sizes get less reliable above ~30 deg.")

    # --- top-down metric image ---------------------------------------------
    M, size, ppm, origin = _rectify_frame(ref, und.shape, cfg)
    rect = cv2.warpPerspective(und, M, size, flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(und.shape[:2], 255, np.uint8), M, size, flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))

    if cfg.white_balance and ref.kind == "aruco":
        rect, gains = _white_balance(rect, valid, ref, ppm, origin)
        info["wb_gains_bgr"] = gains

    # mask out the reference object and its white quiet zone
    pp = ref.plane_pts
    c = pp.mean(0)
    if "exclude_plane_poly" in ref.extra:
        excl = (ref.extra["exclude_plane_poly"] - np.array(origin)) * ppm
    else:
        excl = ((pp - c) * 1.6 + c - np.array(origin)) * ppm
    valid_items = valid.copy()
    cv2.fillConvexPoly(valid_items, excl.astype(np.int32), 0)

    masks, seg_info = segment(
        rect, valid_items, ppm, channel=cfg.channel, min_area_mm2=cfg.min_area_mm2,
        morph_mm=cfg.morph_mm, split_touching=cfg.split_touching,
        min_item_mm=cfg.min_item_mm, use_grabcut=cfg.grabcut,
    )
    info["segmentation"] = seg_info

    # --- measure + grade ----------------------------------------------------
    items, outlines = [], []
    masks.sort(key=lambda m: tuple(np.argwhere(m > 0).mean(0)))
    for i, m in enumerate(masks, start=1):
        meas, outline_mm = measure_mask(
            m, i, ppm, origin, ref.camera_height_mm, ref.camera_xy_mm,
            cfg.height_model if cam is not None else "none",
        )
        d = meas.as_dict()
        if ref.camera_height_mm:
            rho = np.hypot(*(np.array([meas.centroid_x_mm, meas.centroid_y_mm]) - ref.camera_xy_mm))
            d["view_angle_deg"] = round(float(np.degrees(np.arctan2(rho, ref.camera_height_mm))), 1)
            # off-axis items show part of their side: silhouette is stretched radially
            d["off_axis_warning"] = d["view_angle_deg"] > 20.0
        feats = grading.color_features(rect, m)
        d.update({k: round(v, 3) for k, v in feats.items()})
        d.update(grading.grade_rule_based(cfg.profile, d, feats))
        if cfg.grader is not None:
            d["learned_grade"], d["learned_dist"] = grading.predict_centroids(cfg.grader, feats)
        items.append(d)
        outlines.append((m, outline_mm))

    annotated = _annotate_photo(und, ref, items, outlines, ppm, origin)
    annotated_rect = _annotate_rect(rect, items, outlines, ppm, origin, excl)
    return SizerResult(items, ref, rect, annotated, annotated_rect, ppm, info)


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

def _label(d: dict) -> str:
    s = f"#{d['id']} {d['length_mm']:.1f}x{d['width_mm']:.1f}mm"
    if "ripeness" in d:
        s += f" {d['ripeness']}"
    return s


def _put(img, text, org, scale):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(2, int(4 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)


def _annotate_photo(img, ref, items, outlines, ppm, origin):
    vis = img.copy()
    scale = max(0.5, img.shape[1] / 1600)
    if ref.kind == "scale-line":
        a = ref.image_pts[:2].astype(np.int32)
        cv2.line(vis, tuple(a[0]), tuple(a[1]), (255, 0, 255), max(2, int(2 * scale)))
    else:
        cv2.polylines(vis, [ref.image_pts.astype(np.int32)], True, (255, 0, 255), max(2, int(2 * scale)))
    for d, (m, _) in zip(items, outlines):
        # outline as segmented on the plane (before height correction) maps
        # exactly back onto the photo silhouette
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        c_mm = (c + 0.5) / ppm + np.array(origin)
        c_img = ref.plane_to_img(c_mm)
        cv2.polylines(vis, [c_img.astype(np.int32)], True, (0, 255, 0), max(2, int(2 * scale)))
        x, y = c_img.min(0)
        _put(vis, _label(d), (int(x), int(max(20, y - 8))), 0.9 * scale)
    return vis


def _annotate_rect(rect, items, outlines, ppm, origin, excl):
    vis = rect.copy()
    fs = max(0.5, rect.shape[1] / 1600)
    cv2.polylines(vis, [excl.astype(np.int32)], True, (255, 0, 255), 2)
    for d, (m, _) in zip(items, outlines):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        x, y, _, _ = cv2.boundingRect(m)
        _put(vis, _label(d), (x, max(20, y - 6)), 0.8 * fs)
    # 10 mm scale bar
    bar = int(round(10 * ppm))
    H = vis.shape[0]
    cv2.rectangle(vis, (10, H - 20), (10 + bar, H - 14), (0, 0, 0), -1)
    _put(vis, "10 mm", (10, H - 26), 0.6 * fs)
    return vis
