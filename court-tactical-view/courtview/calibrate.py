"""Stages 3-4: match detected lines to the court template and estimate H.

Hypothesise-and-verify (in the spirit of Farin et al., "Robust camera
calibration for sport videos using court models", 2004):

1. Pick two detected lines from each vanishing-point family and two template
   lines from each axis (long / short), in both orders.
2. Their four intersections give four point correspondences -> homography.
3. Score every hypothesis by projecting dense samples of *all* template
   markings (lines and arcs) into the image and checking how many land on
   detected line pixels (distance transform lookup). Everything is batched
   in numpy so tens of thousands of hypotheses take about a second.
4. Refine the best few with an ICP-style loop: match projected samples to
   their nearest line pixel and re-fit H with RANSAC.

H always maps court metres -> image pixels.
"""
import itertools

import cv2
import numpy as np


def _intersect(l1, l2):
    p = np.cross(l1, l2)
    return p[:2] / p[2] if abs(p[2]) > 1e-12 else None


def _batch_homography(src, dst):
    """src, dst: (N, 4, 2). Returns (N, 3, 3) exact 4-point homographies."""
    n = src.shape[0]
    A = np.zeros((n, 8, 8))
    b = np.zeros((n, 8))
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    A[:, 0::2, 0] = x
    A[:, 0::2, 1] = y
    A[:, 0::2, 2] = 1
    A[:, 0::2, 6] = -x * u
    A[:, 0::2, 7] = -y * u
    A[:, 1::2, 3] = x
    A[:, 1::2, 4] = y
    A[:, 1::2, 5] = 1
    A[:, 1::2, 6] = -x * v
    A[:, 1::2, 7] = -y * v
    b[:, 0::2] = u
    b[:, 1::2] = v
    ok = np.abs(np.linalg.det(A)) > 1e-9
    h = np.zeros((n, 8))
    h[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    H = np.concatenate([h, np.ones((n, 1))], 1).reshape(n, 3, 3)
    return H, ok


def _project(H, pts):
    """H: (N,3,3), pts: (M,2) -> (N,M,2) and (N,M) homogeneous w."""
    ph = np.c_[pts, np.ones(len(pts))]
    q = np.einsum("nij,mj->nmi", H, ph)
    w = q[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = q[..., :2] / w[..., None]
    return xy, w


def _convex_quad(q):
    """q: (N,4,2) ordered polygon; True where strictly convex."""
    d = np.roll(q, -1, axis=1) - q
    cr = d[:, :, 0] * np.roll(d, -1, axis=1)[:, :, 1] - d[:, :, 1] * np.roll(d, -1, axis=1)[:, :, 0]
    return np.all(cr > 0, 1) | np.all(cr < 0, 1)


class Scorer:
    def __init__(self, line_mask, template, tau=None, step=0.15, miss_penalty=0.5):
        self.miss_penalty = miss_penalty
        self.h, self.w = line_mask.shape
        self.tau = tau or max(4.0, 0.006 * self.w)
        inv = (line_mask == 0).astype(np.uint8)
        self.dist, labels = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(inv == 0)  # line pixels, row-major = label order
        self.nearest = np.stack([xs, ys], 1).astype(np.float64)
        self.labels = labels
        self.samples = template.sample_points(step)
        self.template = template

    def score(self, H, tau=None):
        """Soft count of template samples that land on detected line pixels."""
        tau = tau or self.tau
        xy, w = _project(H, self.samples)
        x, y = xy[..., 0], xy[..., 1]
        inside = (w > 0) & (x >= 0) & (x < self.w - 1) & (y >= 0) & (y < self.h - 1)
        xi = np.where(inside, x, 0).astype(np.int32)
        yi = np.where(inside, y, 0).astype(np.int32)
        d = self.dist[yi, xi]
        s = np.clip(1 - d / tau, 0, 1) * inside
        # reward samples on paint, penalise visible samples on bare floor
        return s.sum(1) - self.miss_penalty * (inside - s).sum(1), inside.sum(1)

    def correspondences(self, H, tau):
        xy, w = _project(H[None], self.samples)
        xy, w = xy[0], w[0]
        inside = (w > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < self.w - 1) & \
                 (xy[:, 1] >= 0) & (xy[:, 1] < self.h - 1)
        idx = np.nonzero(inside)[0]
        xi, yi = xy[idx, 0].astype(int), xy[idx, 1].astype(int)
        keep = self.dist[yi, xi] < tau
        idx, xi, yi = idx[keep], xi[keep], yi[keep]
        lab = self.labels[yi, xi] - 1
        return self.samples[idx], self.nearest[lab]


def _parallel_pairs(lines, floor_mask):
    """Pairs of image lines that could be parallel court lines.

    Parallel lines on the floor meet at a vanishing point on the horizon,
    which is always above the floor in the image. So a pair whose
    intersection falls on the floor region cannot be parallel in the world.
    """
    h, w = floor_mask.shape
    pairs = []
    for i, j in itertools.combinations(range(len(lines)), 2):
        p = np.cross(lines[i]["line"], lines[j]["line"])
        if abs(p[2]) > 1e-12:
            x, y = p[:2] / p[2]
            if 0 <= x < w and 0 <= y < h and floor_mask[int(y), int(x)]:
                continue
        pairs.append((i, j))
    return pairs


def hypotheses(lines, template, floor_mask):
    """(template_pts (N,4,2), image_pts (N,4,2)) for every line pairing.

    A hypothesis takes one image line pair for a pair of template lines along
    the long axis (y = c) and a disjoint pair for two template lines along the
    short axis (x = c), in every order.
    """
    h, w = floor_mask.shape
    floor = cv2.dilate(floor_mask, np.ones((5, 5), np.uint8)) > 0
    pairs = _parallel_pairs(lines, floor.astype(np.uint8))
    tl_long = list(itertools.permutations(sorted(template.long_lines), 2))
    tl_short = list(itertools.permutations(sorted(template.short_lines), 2))
    tmpl = np.array([[[xa, ya], [xb, ya], [xb, yb], [xa, yb]]
                     for (ya, yb), (xa, xb) in itertools.product(tl_long, tl_short)], float)
    img_quads = []
    for (i, j), (k, l) in itertools.permutations(pairs, 2):
        if len({i, j, k, l}) < 4:
            continue
        Li, Lj = lines[i]["line"], lines[j]["line"]
        Lk, Ll = lines[k]["line"], lines[l]["line"]
        pts = [_intersect(Li, Lk), _intersect(Li, Ll), _intersect(Lj, Ll), _intersect(Lj, Lk)]
        if any(p is None for p in pts):
            continue
        pts = np.array(pts)
        if np.abs(pts).max() > 10 * max(h, w):
            continue
        img_quads.append(pts)
    if not img_quads:
        return np.zeros((0, 4, 2)), np.zeros((0, 4, 2))
    img_quads = np.array(img_quads)
    img_quads = img_quads[_convex_quad(img_quads) &
                          (np.min(np.linalg.norm(img_quads - np.roll(img_quads, 1, 1), axis=2), 1) > 10)]
    n_t, n_i = len(tmpl), len(img_quads)
    src = np.broadcast_to(tmpl[None], (n_i, n_t, 4, 2)).reshape(-1, 4, 2)
    dst = np.broadcast_to(img_quads[:, None], (n_i, n_t, 4, 2)).reshape(-1, 4, 2)
    return src, dst


def floor_coverage(H, template, floor_mask):
    """IoU-like agreement between the projected court and the floor mask."""
    h, w = floor_mask.shape
    poly = np.zeros_like(floor_mask)
    L, W = template.length, template.width
    border = np.concatenate([
        np.stack([np.linspace(0, L, 40), np.zeros(40)], 1),
        np.stack([np.full(40, L), np.linspace(0, W, 40)], 1),
        np.stack([np.linspace(L, 0, 40), np.full(40, W)], 1),
        np.stack([np.zeros(40), np.linspace(W, 0, 40)], 1)])
    xy, wv = _project(H[None], border)
    if not np.all(wv > 0):
        return None
    p = np.clip(xy[0], -4 * w, 5 * w).astype(np.int32)
    cv2.fillPoly(poly, [p], 255)
    f = cv2.dilate(floor_mask, np.ones((25, 25), np.uint8)) > 0
    c = poly > 0
    area = c.sum()
    if area < 0.03 * h * w:  # degenerate: court squashed onto a line or a speck
        return None
    # fraction of the (visible) projected court that lies on the detected floor;
    # the floor mask may be only part of the court, so this is a soft check
    return float((f & c).sum() / area)


def estimate_homography(lines, line_mask, floor_mask, template, top_k=80,
                        refine_iters=6, chunk=4000):
    """Return (H, info) with H mapping court metres -> image px, or (None, info)."""
    scorer = Scorer(line_mask, template)
    fast = Scorer(line_mask, template, step=0.3)
    src, dst = hypotheses(lines, template, floor_mask)
    info = {"n_hypotheses": len(src)}
    if len(src) == 0:
        return None, info
    corners = template.corners()
    best_scores, best_H = [], []
    for s in range(0, len(src), chunk):
        H, ok = _batch_homography(src[s:s + chunk], dst[s:s + chunk])
        # the whole court must lie in front of the camera (no horizon crossing)
        _, wc = _project(H, corners)
        ok &= np.all(wc > 0, 1) | np.all(wc < 0, 1)
        H = H[ok]
        if len(H) == 0:
            continue
        sc, _ = fast.score(H)
        best_scores.append(sc)
        best_H.append(H)
    if not best_H:
        return None, info
    scores = np.concatenate(best_scores)
    Hs = np.concatenate(best_H)
    info["n_valid"] = len(Hs)
    order = np.argsort(-scores)[:top_k]
    results = []
    for idx in order:
        H = Hs[idx].copy()
        for it in range(refine_iters):
            tau = max(2.5, scorer.tau * (1.5 - it / refine_iters))
            a, b = scorer.correspondences(H, tau)
            if len(a) < 12:
                break
            Hn, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
            if Hn is None:
                break
            H = Hn
        sc, n_in = scorer.score(H[None], tau=3.0)
        cov = floor_coverage(H, template, floor_mask)
        if cov is None:  # degenerate or crosses the horizon: reject outright
            continue
        results.append((float(sc[0]) * (0.5 + 0.5 * cov), H, int(n_in[0])))
    if not results:
        return None, info
    results.sort(key=lambda r: -r[0])
    score, H, n_in = results[0]
    info.update(score=score, visible_samples=n_in,
                support=score / max(1, n_in),
                runner_up=results[1][0] if len(results) > 1 else 0.0)
    return H / H[2, 2], info


def homography_from_points(court_pts, image_pts):
    """Manual fallback: >= 4 clicked image points with known court positions."""
    H, _ = cv2.findHomography(np.asarray(court_pts, float), np.asarray(image_pts, float), 0)
    return H


def court_error_m(H_est, H_true, template, img_shape, step=1.0):
    """Mean court-plane error (metres) of H_est vs H_true, up to court symmetry,
    measured over a grid of court points visible in the image."""
    h, w = img_shape[:2]
    g = np.stack(np.meshgrid(np.arange(0, template.length + 1e-9, step),
                             np.arange(0, template.width + 1e-9, step)), -1).reshape(-1, 2)
    xy, wv = _project(H_true[None], g)
    xy, wv = xy[0], wv[0]
    vis = (wv > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    g, xy = g[vis], xy[vis]
    try:
        Hinv = np.linalg.inv(H_est)
    except np.linalg.LinAlgError:
        return float('inf')
    back, _ = _project(Hinv[None], xy)
    back = back[0]
    errs = []
    for S in template.symmetries():
        gs, _ = _project(S[None], g)
        errs.append(np.linalg.norm(back - gs[0], axis=1).mean())
    return float(min(errs))
