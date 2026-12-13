"""Stage 1-2: court-line segmentation and Hough line extraction."""
import cv2
import numpy as np


def court_mask(img, segments=None, k=6, work_width=320, floor_point=None, rank=0):
    """Rough mask of the playing floor.

    Colour-quantise a downscaled copy with k-means (Lab), then pick the floor
    cluster. If straight line segments are given (from a first, floor-agnostic
    pass of the line detector), the floor is the colour that most often
    surrounds them: court paint sits on the court. Otherwise fall back to the
    cluster dominating the lower-middle of the frame. Keep the largest blob
    and fill it with its convex hull so that lines and players are included.
    """
    h, w = img.shape[:2]
    s = work_width / w
    small = cv2.resize(img, (work_width, int(h * s)), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    lab[:, 0] *= 0.25  # chroma matters more than brightness (lighting gradients)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)  # deterministic k-means
    _, labels, _ = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(small.shape[:2])
    sh, sw = labels.shape
    if floor_point is not None:  # user hint: a pixel on the playing surface
        fx, fy = int(floor_point[0] * s), int(floor_point[1] * s)
        votes = labels[max(0, fy - 2):fy + 3, max(0, fx - 2):fx + 3].ravel()
    elif segments is not None and len(segments):
        ring = np.zeros((sh, sw), np.uint8)
        for x1, y1, x2, y2 in segments * s:
            cv2.line(ring, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)
        core = np.zeros_like(ring)
        for x1, y1, x2, y2 in segments * s:
            cv2.line(core, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
        votes = labels[(ring > 0) & (core == 0)]
    else:
        votes = labels[int(sh * 0.45):int(sh * 0.9), int(sw * 0.2):int(sw * 0.8)].ravel()
    counts = np.bincount(votes, minlength=k)
    floor = np.argsort(-counts)[min(rank, k - 1)]  # rank 0 = most votes
    m = (labels == floor).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = (cc == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(m)
    if cnts:
        cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 255)
    return cv2.resize(hull, (w, h), interpolation=cv2.INTER_NEAREST)


def line_mask(img, floor=None, tophat_px=None, thresh=None, use_saturation=True, polarity="bright"):
    """Binary mask of thin, bright, unsaturated strokes (white court paint).

    Two cues, each from a morphological filter at the scale of a line:
      * white top-hat on Lab lightness: paint is brighter than the floor;
      * black-hat on HSV saturation: white paint is *less saturated* than
        wood or coloured floors. This one survives light maple floors where
        the brightness contrast of the lines is tiny and wood grain dominates.
    The cues are summed and thresholded with robust (median/MAD) statistics
    taken on the floor. Strongly coloured pixels (jerseys, ads) are dropped.

    polarity="dark" looks for dark paint instead (black or maroon lines on
    light wood, common on college courts): black-hat on lightness only.
    """
    h, w = img.shape[:2]
    k = tophat_px or max(7, int(round(w / 150)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    if polarity == "dark":
        th = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, se).astype(np.float32)
        use_saturation = False
    else:
        th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, se).astype(np.float32)
    bh = cv2.morphologyEx(sat, cv2.MORPH_BLACKHAT, se).astype(np.float32)
    if thresh is None:
        sel = floor > 0 if floor is not None and floor.any() else np.ones_like(L, bool)

        def robust(v, k, lo):
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med))) * 1.4826
            return max(lo, med + k * mad)
        t_bh, t_th = robust(bh[sel], 2.5, 12.0), robust(th[sel], 6, 20.0)
    else:
        t_bh = t_th = thresh
    m = (th > t_th) if not use_saturation else ((bh > t_bh) | (th > t_th))
    m = m.astype(np.uint8) * 255
    if polarity != "dark":
        m[sat > 90] = 0
    if floor is not None:
        m &= cv2.dilate(floor, np.ones((15, 15), np.uint8))
    return m


def _seg_to_line(x1, y1, x2, y2):
    """Homogeneous line (a, b, c) with a^2 + b^2 = 1."""
    l = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
    return l / np.hypot(l[0], l[1])


def hough_segments(mask, min_len_frac=0.04):
    """Probabilistic Hough on the line mask (used for the floor-agnostic first pass)."""
    h, w = mask.shape
    min_len = max(20, int(min_len_frac * w))
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=30,
                           minLineLength=min_len, maxLineGap=int(min_len * 0.25))
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)


def lsd_segments(img, mask, floor=None, min_len_frac=0.025, min_paint=0.6):
    """Line Segment Detector on the grey image, kept only where it runs along paint.

    LSD (von Gioi et al., 2012) gives clean, sub-pixel edge segments without
    the threshold/gap tuning of Hough, so it does not link texture noise into
    false lines. Each painted line shows up as its two edges; a segment is kept
    when most of its length lies next to line-mask pixels (and on the floor).
    """
    h, w = mask.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(gray)[0]
    if segs is None:
        return np.zeros((0, 4))
    segs = segs.reshape(-1, 4).astype(np.float64)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[L >= max(15, min_len_frac * w)]
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    if floor is not None:
        near &= cv2.dilate(floor, np.ones((15, 15), np.uint8)) > 0
    t = np.linspace(0, 1, 25)
    xs = np.clip(segs[:, None, 0] + t * (segs[:, None, 2] - segs[:, None, 0]), 0, w - 1).astype(int)
    ys = np.clip(segs[:, None, 1] + t * (segs[:, None, 3] - segs[:, None, 1]), 0, h - 1).astype(int)
    return segs[near[ys, xs].mean(1) >= min_paint]


def merge_segments(segs, mask, ang_tol=1.5, dist_tol=6.0):
    """Greedy merge of collinear Hough segments into infinite lines.

    Returns a list of dicts {line: (a,b,c), length: support in px, pts: endpoints}.
    Each merged line is refitted with cv2.fitLine on the mask pixels near it.
    """
    if len(segs) == 0:
        return []
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lengths)
    used = np.zeros(len(segs), bool)
    ys, xs = np.nonzero(mask)
    mpts = np.stack([xs, ys], 1).astype(np.float64)
    out = []
    for i in order:
        if used[i]:
            continue
        li = _seg_to_line(*segs[i])
        group = [i]
        for j in order:
            if used[j] or j == i:
                continue
            lj = _seg_to_line(*segs[j])
            ang = np.degrees(np.arccos(min(1.0, abs(li[:2] @ lj[:2]))))
            d = max(abs(li @ [segs[j, 0], segs[j, 1], 1]), abs(li @ [segs[j, 2], segs[j, 3], 1]))
            if ang < ang_tol and d < dist_tol:
                group.append(j)
        used[group] = True
        ends = segs[group].reshape(-1, 2)
        # refit on mask pixels close to the provisional line, within its extent
        d = np.abs(mpts @ li[:2] + li[2])
        near = mpts[d < 3]
        if len(near) > 10:
            vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            line = _seg_to_line(x0, y0, x0 + vx, y0 + vy)
        else:
            line = li
        dirv = np.array([-line[1], line[0]])
        proj = ends @ dirv
        # support = mask pixels lying on the refitted line (robust to lines
        # that only bridge pieces of arcs or texture)
        on = mpts[np.abs(mpts @ line[:2] + line[2]) < 1.5]
        support = 0.0
        if len(on):
            t = np.round(on @ dirv).astype(int)
            support = float(len(np.unique(t)))
        out.append({"line": line, "length": float(lengths[group].sum()),
                    "extent": float(proj.max() - proj.min()), "support": support,
                    "mid": ends.mean(0)})
    return _suppress_duplicates(out, mask.shape)


def _suppress_duplicates(lines, shape, tol=8.0):
    """Drop lines that run within `tol` px of a stronger line across the frame."""
    h, w = shape
    lines = sorted(lines, key=lambda L: -L["support"])
    kept = []
    for L in lines:
        a, b, c = L["line"]
        dirv = np.array([-b, a])
        probe = [L["mid"] + s * dirv for s in (-0.25 * w, 0.0, 0.25 * w)]
        dup = False
        for K in kept:
            if all(abs(K["line"] @ [p[0], p[1], 1.0]) < tol for p in probe):
                dup = True
                break
        if not dup:
            kept.append(L)
    return kept


def detect_lines(img, max_lines=10, floor_point=None, polarity="bright", floor_rank=0,
                 debug=None):
    """Full stage 1-2. Returns (lines sorted by support, line mask, floor mask)."""
    # floor-agnostic first pass: lightness cue only (saturation fires on crowds)
    first = hough_segments(line_mask(img, use_saturation=False, polarity=polarity))
    floor = court_mask(img, first, floor_point=floor_point, rank=floor_rank)
    lm = line_mask(img, floor, polarity=polarity)
    segs = np.vstack([lsd_segments(img, lm, floor), hough_segments(lm)])
    lines = merge_segments(segs, lm)[:max_lines]
    if debug is not None:
        debug.update(floor=floor, line_mask=lm, segments=segs, lines=lines)
    return lines, lm, floor
