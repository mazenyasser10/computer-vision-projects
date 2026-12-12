"""Inverse warping onto a shared canvas, plus optional cylindrical projection."""
import cv2
import numpy as np


def image_corners(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def project(H, pts):
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


def canvas_bounds(homographies: dict, shapes: dict):
    pts = np.vstack([project(H, image_corners(shapes[k])) for k, H in homographies.items()])
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def inverse_warp(image, H, canvas_offset, canvas_size, weight=None):
    """Warp ``image`` with H into a canvas using *inverse* mapping.

    For every canvas pixel inside the image's projected footprint we compute
    the source location p = H^-1 q and sample it bilinearly (cv2.remap). This
    avoids the holes that forward warping leaves. Returns the warped image,
    its validity mask and the (x, y) top-left of the patch in canvas coords,
    so only the footprint (not the whole canvas) is stored per image.
    """
    ox, oy = canvas_offset
    W, Hc = canvas_size
    fp = project(H, image_corners(image.shape))
    x0 = max(int(np.floor(fp[:, 0].min())) - ox, 0)
    y0 = max(int(np.floor(fp[:, 1].min())) - oy, 0)
    x1 = min(int(np.ceil(fp[:, 0].max())) - ox + 1, W)
    y1 = min(int(np.ceil(fp[:, 1].max())) - oy + 1, Hc)
    xs, ys = np.meshgrid(np.arange(x0, x1) + ox, np.arange(y0, y1) + oy)
    Hinv = np.linalg.inv(H)
    den = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    mx = ((Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / den).astype(np.float32)
    my = ((Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / den).astype(np.float32)
    warped = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    h, w = image.shape[:2]
    mask = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1) & (den > 0)
    wwarp = None
    if weight is not None:
        wwarp = cv2.remap(weight, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wwarp[~mask] = 0
        mask &= wwarp > 0  # e.g. the empty corners left by a cylindrical projection
    return warped, mask, (x0, y0), wwarp


def cylindrical(image, focal):
    """Project an image onto a cylinder of radius ``focal`` (pixels).

    Rotating the camera about its vertical axis becomes a horizontal shift on
    the cylinder, which keeps wide (>~120 deg) panoramas from blowing up the
    way a single planar homography does.
    """
    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    theta = (xs - cx) / focal
    hh = (ys - cy) / focal
    mx = (focal * np.tan(theta) + cx).astype(np.float32)
    my = (focal * hh / np.cos(theta) + cy).astype(np.float32)
    out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return out, valid
