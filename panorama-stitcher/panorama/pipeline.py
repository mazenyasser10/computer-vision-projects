"""End-to-end N-image panorama stitching."""
import logging
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from . import blend as B
from .features import detect, make_detector, match
from .homography import ransac_homography
from .ordering import PairMatch, align, is_valid_pair, left_to_right
from .warp import canvas_bounds, cylindrical, inverse_warp

log = logging.getLogger(__name__)


@dataclass
class StitchResult:
    panorama: np.ndarray
    valid: np.ndarray
    reference: int
    order: list                     # left-to-right image indices that were used
    dropped: list                   # indices that could not be attached
    pairs: list = field(default_factory=list)  # all accepted PairMatch objects
    tree_edges: list = field(default_factory=list)


def resize_max(img, max_dim):
    if not max_dim:
        return img
    s = max_dim / max(img.shape[:2])
    if s >= 1:
        return img
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def stitch(images, detector="sift", ratio=0.75, ransac_thresh=4.0, blender="multiband",
           levels=5, max_dim=1600, cylindrical_focal=None, crop=False, min_inliers=15,
           use_opencv_ransac=False, debug_dir=None, max_canvas_mp=60) -> StitchResult:
    """Stitch a list of BGR images (any order) into one panorama.

    cylindrical_focal: None for planar homographies, a focal length in pixels
    (at the working resolution), or "auto" to guess 0.75 * image width.
    """
    if len(images) < 2:
        raise ValueError("need at least 2 images")
    imgs = [resize_max(im, max_dim) for im in images]
    weights = []
    if cylindrical_focal is not None:
        warped = []
        for im in imgs:
            f = 0.75 * im.shape[1] if cylindrical_focal == "auto" else float(cylindrical_focal)
            cyl, valid = cylindrical(im, f)
            warped.append(cyl)
            weights.append(B.border_weight(cyl.shape, valid))
        imgs = warped
    else:
        weights = [B.border_weight(im.shape) for im in imgs]

    det = make_detector(detector)
    feats = [detect(im, det) for im in imgs]
    log.info("keypoints per image: %s", [len(f.keypoints) for f in feats])

    pairs = []
    for i, j in combinations(range(len(imgs)), 2):
        m = match(feats[j], feats[i], ratio)  # j -> i
        if len(m) < 4:
            continue
        src = feats[j].keypoints[m[:, 0]]
        dst = feats[i].keypoints[m[:, 1]]
        if cylindrical_focal is not None:
            # on a cylinder, camera pan ~ translation: a similarity model is enough and stabler
            A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                 ransacReprojThreshold=ransac_thresh)
            H = None if A is None else np.vstack([A, [0, 0, 1]])
            inl = np.zeros(len(src), bool) if inl is None else inl.ravel().astype(bool)
        else:
            H, inl = ransac_homography(src, dst, ransac_thresh, use_opencv=use_opencv_ransac)
        n_in = int(inl.sum())
        ok = H is not None and is_valid_pair(len(m), n_in, min_inliers)
        log.info("pair (%d,%d): %d matches, %d inliers -> %s", i, j, len(m), n_in,
                 "overlap" if ok else "rejected")
        if ok:
            pairs.append(PairMatch(i, j, H, len(m), n_in))
            if debug_dir:
                _draw_matches(debug_dir, i, j, imgs, feats, m, inl)
    if not pairs:
        raise RuntimeError("no overlapping image pairs found; check overlap (~40%) and texture")

    al = align(len(imgs), pairs)
    if al.dropped:
        log.warning("could not attach images %s (not enough overlap)", al.dropped)

    shapes = {k: imgs[k].shape for k in al.H_to_ref}
    x0, y0, W, Hc = canvas_bounds(al.H_to_ref, shapes)
    if W * Hc > max_canvas_mp * 1e6:
        raise RuntimeError(
            f"canvas would be {W}x{Hc}; the planar projection is blowing up. "
            "Use --cylindrical auto for wide (>120 deg) panoramas.")
    patches = []
    for k, Hk in al.H_to_ref.items():
        img, mask, off, wgt = inverse_warp(imgs[k], Hk, (x0, y0), (W, Hc), weights[k])
        patches.append((img, mask, off, wgt))
    if blender == "feather":
        pano, valid = B.feather(patches, (Hc, W))
    elif blender == "multiband":
        pano, valid = B.multiband(patches, (Hc, W), levels)
    elif blender == "none":
        pano, valid = _overwrite(patches, (Hc, W))
    else:
        raise ValueError(f"unknown blender {blender!r}")
    if crop:
        pano = B.crop_to_valid(pano, valid)
        valid = np.ones(pano.shape[:2], bool)
    return StitchResult(pano, valid, al.reference, left_to_right(al, [im.shape for im in imgs]),
                        al.dropped, pairs, al.tree_edges)


def _overwrite(patches, hw):
    """No blending: later images simply overwrite earlier ones (baseline for the report)."""
    out = np.zeros(hw + (3,), np.uint8)
    valid = np.zeros(hw, bool)
    for img, mask, (x, y), _ in patches:
        h, w = mask.shape
        out[y:y + h, x:x + w][mask] = img[mask]
        valid[y:y + h, x:x + w] |= mask
    return out, valid


def _draw_matches(debug_dir, i, j, imgs, feats, m, inl):
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    kj = [cv2.KeyPoint(float(x), float(y), 1) for x, y in feats[j].keypoints]
    ki = [cv2.KeyPoint(float(x), float(y), 1) for x, y in feats[i].keypoints]
    dm = [cv2.DMatch(int(a), int(b), 0) for (a, b), keep in zip(m, inl) if keep]
    vis = cv2.drawMatches(imgs[j], kj, imgs[i], ki, dm[:300], None,
                          matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(d / f"matches_{j}_to_{i}.jpg"), vis)
