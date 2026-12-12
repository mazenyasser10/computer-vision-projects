"""Feather and multi-band (Laplacian pyramid) blending of warped patches.

Each ``patch`` is (image, mask, (x, y) offset, weight), all in canvas coords.
The per-pixel weight is the distance to the source image border, warped into
the canvas, so pixels near an image centre count more than pixels near its edge.
"""
import cv2
import numpy as np


def border_weight(shape, valid=None):
    """Distance-to-border weight map for a source image, in [0, 1]."""
    h, w = shape[:2]
    m = np.ones((h, w), np.uint8) if valid is None else valid.astype(np.uint8)
    m = np.pad(m, 1)  # so the outer border counts as 'outside'
    d = cv2.distanceTransform(m, cv2.DIST_L2, 3)[1:-1, 1:-1]
    return (d / max(d.max(), 1e-6)).astype(np.float32)


def _place(canvas_hw, patch_arr, off):
    out = np.zeros(canvas_hw + patch_arr.shape[2:], patch_arr.dtype)
    x, y = off
    h, w = patch_arr.shape[:2]
    out[y:y + h, x:x + w] = patch_arr
    return out


def feather(patches, canvas_hw):
    acc = np.zeros(canvas_hw + (3,), np.float64)
    wsum = np.zeros(canvas_hw, np.float64)
    for img, mask, (x, y), wgt in patches:
        h, w = mask.shape
        wm = (wgt if wgt is not None else mask.astype(np.float32)) * mask
        acc[y:y + h, x:x + w] += img.astype(np.float64) * wm[..., None]
        wsum[y:y + h, x:x + w] += wm
    valid = wsum > 1e-8
    out = np.zeros_like(acc)
    out[valid] = acc[valid] / wsum[valid, None]
    return np.clip(out, 0, 255).astype(np.uint8), valid


def _gauss_pyr(a, levels):
    pyr = [a]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(a, levels):
    g = _gauss_pyr(a, levels)
    lap = []
    for i in range(levels):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        lap.append(g[i] - up)
    lap.append(g[-1])
    return lap


def fill_outside(img, mask):
    """Pull-push fill of pixels outside ``mask`` with smoothed nearby colours.

    Without this, the black area around each warped image leaks into its
    Laplacian pyramid and shows up as a dark halo along the panorama border.
    """
    m = mask.astype(np.float32)
    levels = []
    a, w = img * m[..., None], m
    while min(w.shape) > 4:
        levels.append((a, w))
        a, w = cv2.pyrDown(a), cv2.pyrDown(w)
    fill = a / np.maximum(w, 1e-6)[..., None]
    for a, w in reversed(levels):
        up = cv2.pyrUp(fill, dstsize=(w.shape[1], w.shape[0]))
        cur = a / np.maximum(w, 1e-6)[..., None]
        fill = np.where((w > 1e-3)[..., None], cur, up)
    return np.where(mask[..., None], img, fill).astype(np.float32)


def multiband(patches, canvas_hw, levels=5):
    """Burt & Adelson multi-band blending.

    1. Every canvas pixel is assigned to the image with the largest weight
       there, which gives hard seam masks.
    2. Low frequencies are blended over a wide region (blurred masks at coarse
       pyramid levels) and high frequencies over a narrow one, so seams vanish
       without ghosting fine detail.
    """
    H, W = canvas_hw
    levels = max(1, min(levels, int(np.log2(max(min(H, W), 2))) - 1))
    best = np.full(canvas_hw, -1.0, np.float32)
    owner = np.full(canvas_hw, -1, np.int32)
    for k, (img, mask, (x, y), wgt) in enumerate(patches):
        h, w = mask.shape
        wm = np.where(mask, wgt if wgt is not None else 1.0, -1.0).astype(np.float32)
        sub_b, sub_o = best[y:y + h, x:x + w], owner[y:y + h, x:x + w]
        better = wm > sub_b
        sub_b[better] = wm[better]
        sub_o[better] = k

    # pad canvas to a multiple of 2**levels so pyramids line up exactly
    m = 2 ** levels
    Hp, Wp = -(-H // m) * m, -(-W // m) * m
    acc = [None] * (levels + 1)
    wacc = [None] * (levels + 1)
    for k, (img, mask, off, _) in enumerate(patches):
        full = np.zeros((Hp, Wp, 3), np.float32)
        full[:H, :W] = _place(canvas_hw, img.astype(np.float32), off)
        sel = np.zeros((Hp, Wp), np.float32)
        sel[:H, :W] = (owner == k)
        valid = np.zeros((Hp, Wp), np.float32)
        valid[:H, :W] = _place(canvas_hw, mask.astype(np.float32), off)
        lap = _lap_pyr(fill_outside(full, valid > 0), levels)
        gw = _gauss_pyr(sel, levels)
        for i in range(levels + 1):
            wi = gw[i][..., None]
            acc[i] = lap[i] * wi if acc[i] is None else acc[i] + lap[i] * wi
            wacc[i] = wi if wacc[i] is None else wacc[i] + wi
    for i in range(levels + 1):
        acc[i] = acc[i] / np.maximum(wacc[i], 1e-6)
    out = acc[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc[i].shape[1], acc[i].shape[0])) + acc[i]
    out = out[:H, :W]
    valid = owner >= 0
    out[~valid] = 0
    return np.clip(out, 0, 255).astype(np.uint8), valid


def crop_to_valid(image, valid):
    """Shrink the bounding box until no border row/column has empty pixels."""
    ys, xs = np.where(valid)
    if len(ys) == 0:
        return image
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    while y1 > y0 and x1 > x0:
        sides = {
            "top": (~valid[y0, x0:x1 + 1]).mean(), "bottom": (~valid[y1, x0:x1 + 1]).mean(),
            "left": (~valid[y0:y1 + 1, x0]).mean(), "right": (~valid[y0:y1 + 1, x1]).mean(),
        }
        side, frac = max(sides.items(), key=lambda kv: kv[1])
        if frac == 0:
            break
        if side == "top":
            y0 += 1
        elif side == "bottom":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    return image[y0:y1 + 1, x0:x1 + 1]
