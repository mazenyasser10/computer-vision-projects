"""Produce segmentation on the rectified (top-down, metric) image.

Default: Otsu threshold on the channel that best separates produce from a
plain background, then morphology + hole filling. Optional refinements:
watershed to split touching items and GrabCut to tighten each boundary.
"""

from __future__ import annotations

import cv2
import numpy as np

CHANNELS = ("chroma", "saturation", "gray_dark", "gray_light", "a_star", "b_star")


def channel_image(bgr: np.ndarray, name: str) -> np.ndarray:
    """Return a uint8 single-channel image where produce should be *high*
    (except gray_* which encode polarity in their name)."""
    if name in ("chroma", "a_star", "b_star"):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
        if name == "chroma":
            c = np.sqrt(a * a + b * b)
            return np.clip(c * 2.0, 0, 255).astype(np.uint8)
        return np.clip((a if name == "a_star" else b) + 128.0, 0, 255).astype(np.uint8)
    if name == "saturation":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if name == "gray_dark":
        return 255 - gray
    if name == "gray_light":
        return gray
    raise ValueError(f"unknown channel {name!r}; choose from {CHANNELS} or 'auto'")


def otsu(values: np.ndarray) -> tuple[float, float]:
    """Otsu threshold of a 1-D uint8 sample plus its separability
    eta = between-class variance / total variance (0..1)."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128.0, 0.0
    p = hist / total
    levels = np.arange(256, dtype=np.float64)
    omega = np.cumsum(p)
    mu = np.cumsum(p * levels)
    mu_t = mu[-1]
    var_t = float(np.sum(p * (levels - mu_t) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega))
    sb = np.nan_to_num(sb)
    k = int(np.argmax(sb))
    eta = float(sb[k] / var_t) if var_t > 0 else 0.0
    return k + 0.5, eta


def pick_channel(bgr: np.ndarray, valid: np.ndarray) -> tuple[str, float]:
    best = ("chroma", -1.0)
    for name in CHANNELS:
        if name.endswith("_star"):
            continue  # specialised; only on request
        ch = channel_image(bgr, name)
        _, eta = otsu(ch[valid > 0])
        if eta > best[1]:
            best = (name, eta)
    return best


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out


def _crease_seeds(bgr: np.ndarray, mask: np.ndarray, px_per_mm: float, min_seed_px: float):
    """Seeds from cutting the mask along dark creases (black-hat of grey).

    Touching fruit are separated by a thin shadowed seam; removing pixels with
    a strong black-hat response splits the blob into one core per item. The
    black-hat threshold is swept and the one giving the most cores is kept.
    """
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = int(8 * px_per_mm) | 1
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * px_per_mm) | 1,) * 2)
    best = (0, None)
    for t in (40, 30, 20, 15, 10):
        cut = mask.copy()
        cut[bh > t] = 0
        cut = cv2.morphologyEx(cut, cv2.MORPH_OPEN, se)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cut)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_seed_px]
        if len(keep) > best[0]:
            seeds = np.zeros(mask.shape, np.int32)
            for j, i in enumerate(keep, start=1):
                seeds[lab == i] = j
            best = (len(keep), seeds)
    return best


def _distance_seeds(mask: np.ndarray, min_sep_px: float):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    k = max(3, int(min_sep_px) | 1)
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    peaks = ((dist >= dil - 1e-3) & (dist > 0.35 * min_sep_px)).astype(np.uint8)
    n, seeds = cv2.connectedComponents(peaks)
    return n - 1, seeds.astype(np.int32)


def watershed_split(bgr: np.ndarray, mask: np.ndarray, min_sep_px: float,
                    px_per_mm: float | None = None) -> np.ndarray:
    """Split touching blobs. Returns an int32 label image (0 = background).

    Seeds come from dark creases between items when that finds >= 2 per blob
    (works for elongated fruit), else from distance-transform maxima.
    """
    n, seeds = 0, None
    if px_per_mm:
        min_seed_px = np.pi * (0.5 * min_sep_px) ** 2  # core radius >= min_item/4
        n, seeds = _crease_seeds(bgr, mask, px_per_mm, min_seed_px)
    nd, dseeds = _distance_seeds(mask, min_sep_px)
    if n < max(2, nd):
        n, seeds = nd, dseeds
    if n == 0:
        n, seeds = cv2.connectedComponents(mask)
        n -= 1
    markers = np.where(seeds > 0, seeds + 1, 0).astype(np.int32)
    bg = cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0
    markers[bg] = 1
    markers = cv2.watershed(bgr, markers)
    labels = np.where(markers > 1, markers - 1, 0).astype(np.int32)
    labels[mask == 0] = 0
    return merge_convex(labels)


def _solidity(m: np.ndarray) -> float:
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float((m > 0).sum() / hull) if hull > 0 else 0.0


def merge_convex(labels: np.ndarray, min_solidity: float = 0.95) -> np.ndarray:
    """Undo over-splitting: merge touching regions whose union is still convex
    (one fruit cut by a highlight/crease). Two different fruit side by side
    leave a concave notch, so their union stays below the threshold."""
    k = np.ones((5, 5), np.uint8)
    changed = True
    while changed:
        changed = False
        ids = [i for i in np.unique(labels) if i > 0]
        best = None
        for i in ids:
            mi = (labels == i).astype(np.uint8) * 255
            near = np.unique(labels[(cv2.dilate(mi, k) > 0) & (mi == 0)])
            for j in near:
                if j <= i:
                    continue
                u = ((labels == i) | (labels == j)).astype(np.uint8) * 255
                # watershed leaves a 1-px seam; close it before measuring
                u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, k)
                sol = _solidity(u)
                if sol >= min_solidity and (best is None or sol > best[0]):
                    best = (sol, i, j)
        if best:
            labels[labels == best[2]] = best[1]
            changed = True
    return labels


def grabcut_refine(bgr: np.ndarray, mask: np.ndarray, ring_px: int, iters: int = 4) -> np.ndarray:
    """Tighten one object's mask with GrabCut initialised from the Otsu mask."""
    x, y, w, h = cv2.boundingRect(mask)
    pad = 2 * ring_px
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
    crop_m = mask[y0:y1, x0:x1]
    crop = bgr[y0:y1, x0:x1]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    sure_fg = cv2.erode(crop_m, k)
    maybe = cv2.dilate(crop_m, k)
    gc = np.full(crop_m.shape, cv2.GC_BGD, np.uint8)
    gc[maybe > 0] = cv2.GC_PR_BGD
    gc[crop_m > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any() or not (gc == cv2.GC_BGD).any():
        return mask
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    refined = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # keep the component overlapping the original object
    n, lab, stats, _ = cv2.connectedComponentsWithStats(refined)
    if n > 2:
        overlap = [((lab == i) & (crop_m > 0)).sum() for i in range(1, n)]
        refined = np.where(lab == 1 + int(np.argmax(overlap)), 255, 0).astype(np.uint8)
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = fill_holes(refined)
    return out


def segment(
    bgr: np.ndarray,
    valid: np.ndarray,
    px_per_mm: float,
    channel: str = "auto",
    min_area_mm2: float = 50.0,
    morph_mm: float = 1.5,
    split_touching: bool = False,
    min_item_mm: float = 15.0,
    use_grabcut: bool = False,
) -> tuple[list[np.ndarray], dict]:
    """Return (list of per-item uint8 masks, info dict)."""
    info: dict = {}
    if channel == "auto":
        channel, eta = pick_channel(bgr, valid)
        info["channel_auto"] = True
    ch = channel_image(bgr, channel)
    thr, eta = otsu(ch[valid > 0])
    info.update(channel=channel, threshold=thr, separability=eta)

    mask = np.where((ch > thr) & (valid > 0), 255, 0).astype(np.uint8)
    # produce should be the minority class; if not, the polarity is inverted
    if (mask > 0).sum() > 0.5 * (valid > 0).sum():
        mask = np.where((ch <= thr) & (valid > 0), 255, 0).astype(np.uint8)
        info["inverted"] = True

    k = max(3, int(round(morph_mm * px_per_mm)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    mask = fill_holes(mask)

    if split_touching:
        labels = watershed_split(bgr, mask, min_item_mm * px_per_mm / 2.0, px_per_mm)
        items = [np.where(labels == i, 255, 0).astype(np.uint8) for i in range(1, labels.max() + 1)]
    else:
        n, lab = cv2.connectedComponents(mask)
        items = [np.where(lab == i, 255, 0).astype(np.uint8) for i in range(1, n)]

    min_area_px = min_area_mm2 * px_per_mm ** 2
    items = [m for m in items if (m > 0).sum() >= min_area_px]

    # drop blobs cut by the edge of the photo footprint (partially visible)
    edge = cv2.dilate(255 - valid, np.ones((3, 3), np.uint8))
    kept, cut = [], 0
    for m in items:
        if ((m > 0) & (edge > 0)).any():
            cut += 1
        else:
            kept.append(m)
    info["dropped_at_border"] = cut

    if use_grabcut:
        ring = max(2, int(round(2.0 * px_per_mm)))
        kept = [grabcut_refine(bgr, m, ring) for m in kept]
    return kept, info
