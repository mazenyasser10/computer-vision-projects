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


def _fix_sign(H, template):
    """Scale H so that w > 0 at the court centre (points in front of the camera)."""
    c = H @ np.array([template.length / 2, template.width / 2, 1.0])
    return -H if c[2] < 0 else H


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
    def __init__(self, line_mask, template, tau=None, step=0.15, miss_penalty=0.5,
                 floor_mask=None):
        self.miss_penalty = miss_penalty
        self.floor = None
        if floor_mask is not None:
            self.floor = cv2.dilate(floor_mask, np.ones((25, 25), np.uint8)) > 0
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
        score = s.sum(1) - self.miss_penalty * (inside - s).sum(1)
        if self.floor is not None:
            # the court must sit on the floor: scale by the share of visible
            # template samples that fall inside the floor mask
            on = (self.floor[yi, xi] & inside).sum(1) / np.maximum(1, inside.sum(1))
            score = np.where(score > 0, score * on, score)
        return score, inside.sum(1)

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


class _FloorCache:
    """Half-resolution floor masks reused by every coverage check."""

    def __init__(self, floor_mask, scale=0.5):
        self.scale = scale
        self.full_shape = floor_mask.shape
        self.area = max(1, int((floor_mask > 0).sum()))
        dil = cv2.dilate(floor_mask, np.ones((25, 25), np.uint8))
        self.dil = cv2.resize(dil, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0


def floor_coverage(H, template, floor_mask, cache=None):
    """Share of the projected court that lies on the (dilated) floor mask, or
    None if the projection is degenerate or crosses the horizon."""
    c = cache or _FloorCache(floor_mask)
    h, w = c.full_shape
    L, W = template.length, template.width
    border = np.array([[0, 0], [L, 0], [L, W], [0, W]], float)
    border = np.concatenate([np.linspace(border[i], border[(i + 1) % 4], 20) for i in range(4)])
    xy, wv = _project(H[None], border)
    if np.all(wv < 0):  # same homography, opposite overall sign
        wv = -wv
    if not np.all(wv > 0):
        return None
    p = np.clip(xy[0], -4 * w, 5 * w)
    sh, sw = c.dil.shape
    poly = np.zeros((sh, sw), np.uint8)
    cv2.fillPoly(poly, [np.round(p * c.scale).astype(np.int32)], 255)
    inside = poly > 0
    area = int(inside.sum()) / (c.scale ** 2)
    if area < 0.004 * h * w or area < 0.15 * c.area:
        return None  # degenerate: court squashed onto a line or a speck
    # fraction of the (visible) projected court that lies on the detected floor;
    # the floor mask may be only part of the court, so this is a soft check
    return float((c.dil & inside).sum() / max(1, inside.sum()))


def estimate_homography(lines, line_mask, floor_mask, template, top_k=2500, refine_k=15,
                        refine_iters=6, chunk=4000):
    """Return (H, info) with H mapping court metres -> image px, or (None, info)."""
    scorer = Scorer(line_mask, template)
    fast = Scorer(line_mask, template, step=0.3, floor_mask=floor_mask)
    src, dst = hypotheses(lines, template, floor_mask)
    info = {"n_hypotheses": len(src)}
    if len(src) == 0:
        return None, info
    corners = template.corners()
    floor_area = max(1.0, float((floor_mask > 0).sum()))
    best_scores, best_H = [], []
    for s in range(0, len(src), chunk):
        H, ok = _batch_homography(src[s:s + chunk], dst[s:s + chunk])
        # the whole court must lie in front of the camera (no horizon crossing)
        cxy, wc = _project(H, corners)
        ok &= np.all(wc > 0, 1) | np.all(wc < 0, 1)
        # the projected court must be about as big as the floor region: kills
        # hypotheses that squash the court onto one or two painted lines
        x, y = cxy[..., 0], cxy[..., 1]
        area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, 1))
        with np.errstate(invalid="ignore"):
            ok &= (area > 0.2 * floor_area) & (area < 5.0 * floor_area)
        H = H[ok] * np.sign(wc[ok, :1])[:, :, None]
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

    paint_cache = paint_on_floor(line_mask, floor_mask)
    fcache = _FloorCache(floor_mask)

    def f1_of(H):
        cov = floor_coverage(H, template, floor_mask, fcache)
        if cov is None:  # degenerate or crosses the horizon
            return None
        sc, n_in = scorer.score(H[None], tau=3.0)
        recall = max(0.0, float(sc[0])) / max(1, int(n_in[0]))
        precision = explained_paint(H, template, line_mask, floor_mask, cache=paint_cache)
        f1 = 2 * recall * precision / max(1e-9, recall + precision)
        return f1 * (0.5 + 0.5 * cov), recall, precision, int(n_in[0])

    # stage 2: rank the fast-score survivors by F1 (recall of the template on
    # paint x precision of the paint explained by the template)
    staged = []
    for idx in order:
        H = _fix_sign(Hs[idx].copy(), template)
        r = f1_of(H)
        if r is not None:
            staged.append((r[0], H))
    staged.sort(key=lambda r: -r[0])

    # stage 3: ICP-style refinement of the best few, keeping only improvements
    results = []
    for f1, H in staged[:refine_k]:
        cur = f1
        for it in range(refine_iters):
            tau = max(2.5, scorer.tau * (1.5 - it / refine_iters))
            a, b = scorer.correspondences(H, tau)
            if len(a) < 12:
                break
            Hn, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
            if Hn is None:
                break
            Hn = _fix_sign(Hn, template)
            r = f1_of(Hn)
            if r is None or r[0] <= cur:  # ICP can drift onto logos/crowd
                break
            H, cur = Hn, r[0]
        r = f1_of(H)
        results.append((r[0], H, r[3], r[1], r[2]))
    if not results:
        return None, info
    results.sort(key=lambda r: -r[0])
    score, H, n_in, recall, precision = results[0]
    info.update(score=score, visible_samples=n_in, recall=recall, precision=precision,
                support=score, runner_up=results[1][0] if len(results) > 1 else 0.0)
    return H / H[2, 2], info


def paint_on_floor(line_mask, floor_mask, scale=0.5):
    """Paint pixels on the floor, downsampled for fast precision checks."""
    on = ((line_mask > 0) & (cv2.dilate(floor_mask, np.ones((25, 25), np.uint8)) > 0))
    small = cv2.resize(on.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small > 0, scale


def explained_paint(H, template, line_mask, floor_mask, tol=4, cache=None):
    """Precision: share of the paint pixels on the floor that the projected
    template explains (within `tol` px). A wrong or squashed court leaves most
    of the real markings unexplained, however well its own samples hit paint.
    Computed at half resolution for speed; pass `cache` from paint_on_floor."""
    on, scale = cache if cache is not None else paint_on_floor(line_mask, floor_mask)
    n = int(on.sum())
    if not n:
        return 0.0
    h, w = on.shape
    render = np.zeros((h, w), np.uint8)
    S = np.diag([scale, scale, 1.0]) @ H
    pls = template.polylines(step=0.2)
    xy, wv = _project(S[None], np.concatenate(pls))
    xy, wv = np.clip(xy[0], -4 * w, 5 * w), wv[0]
    polys, i = [], 0
    for pl in pls:
        seg = slice(i, i + len(pl))
        i += len(pl)
        if np.all(wv[seg] > 0):
            polys.append(np.round(xy[seg]).astype(np.int32))
    cv2.polylines(render, polys, False, 255, max(1, int(round(2 * tol * scale)) + 1))
    return float((on & (render > 0)).sum() / n)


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
