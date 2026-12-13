"""Classical preprocessing: binarization and connected-component segmentation.

Pipeline for a photo or scan of Arabic writing:

1. ``binarize``      grey -> blur -> Otsu (clean scans) or adaptive Gaussian
                     threshold (uneven lighting) -> ink = 255 -> small morphological open/close.
2. ``components``    ``cv2.connectedComponentsWithStats`` -> drop specks.
3. ``group``         Arabic letters are often several components (the body plus
                     1-3 dots, or a hamza above alef). Components whose x-ranges
                     overlap are merged into one character.
4. ``order``         characters sorted right-to-left (Arabic reading order),
                     line by line, top to bottom.
5. ``to_model_input`` crop -> pad to a square with margin -> 32x32 -> match the
                     stroke thickness of the training data.

Limitation (by design of this brief): segmentation by connected components only
separates letters that are written apart. In joined cursive script several
letters form one component, so the word reader below targets text written with
separated letters (isolated forms), which is what AHCD/Hijja contain.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def remove_rules(mask, frac=0.25):
    """Delete ruled-paper lines: ink runs that are long and thin (morphological opening
    with a long horizontal / vertical kernel finds them; letters are shorter)."""
    h, w = mask.shape
    lines = np.zeros_like(mask)
    for k in [(max(15, int(w * frac)), 1), (1, max(15, int(h * 0.6)))]:
        lines |= cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
    lines = cv2.dilate(lines, np.ones((5, 5), np.uint8))
    out = mask & ~lines
    # strokes that crossed a line get a small gap; bridge it vertically
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))


def binarize(img, method="auto", block=35, c=10, rules=True):
    """Return a uint8 mask, ink = 255. Works for dark-on-light and light-on-dark.
    ``rules=True`` also removes ruled-paper lines."""
    g = cv2.GaussianBlur(to_gray(img), (5, 5), 0)
    if method == "auto":
        # Uneven illumination -> large spread of the background brightness -> adaptive.
        bg = cv2.medianBlur(g, 31) if min(g.shape) > 31 else g
        method = "adaptive" if np.percentile(bg, 95) - np.percentile(bg, 5) > 60 else "otsu"
    if method == "otsu":
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block | 1, c)
    # Ink is the minority class.
    if (m > 0).mean() > 0.5:
        m = 255 - m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return remove_rules(m) if rules else m


@dataclass
class Box:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int
    area: int

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    def merge(self, o):
        return Box(min(self.x0, o.x0), min(self.y0, o.y0), max(self.x1, o.x1), max(self.y1, o.y1), self.area + o.area)


def components(mask, rel_area=0.05, min_area=6):
    """Connected components, minus specks. A speck is smaller than ``rel_area`` x the
    median component area (dots of letters are ~10-20 % of a letter body, noise is less)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []
    areas = stats[1:, 4]
    thr = max(min_area, rel_area * np.median(areas[areas >= min_area]) if (areas >= min_area).any() else min_area)
    H, W = mask.shape
    out = []
    for x, y, w, h, a in stats[1:]:
        touches = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        # leftovers of a faint vertical margin line that broke into pieces near the edge
        margin_piece = w <= 5 and h >= 2 * w and (x < 0.03 * W or x + w > 0.97 * W)
        if a < thr or (touches and min(w, h) <= 4) or margin_piece:
            continue
        out.append(Box(int(x), int(y), int(x + w), int(y + h), int(a)))
    return out


def group(boxes, overlap=0.4):
    """Merge components that overlap horizontally (dots / hamza with their letter body).

    Two boxes merge if the x-overlap covers ``overlap`` of the narrower box and they are
    vertically close (within 1.5x the taller box's height), so separate text lines don't merge.
    """
    boxes = sorted(boxes, key=lambda b: -b.area)
    out = []
    for b in boxes:
        for i, g in enumerate(out):
            ov = min(b.x1, g.x1) - max(b.x0, g.x0)
            gap = max(b.y0 - g.y1, g.y0 - b.y1)
            if ov >= overlap * min(b.w, g.w) and gap < 1.5 * max(b.h, g.h):
                out[i] = g.merge(b)
                break
        else:
            out.append(b)
    return out


def text_lines(mask, peak_frac=0.4, min_sep=None, valley_frac=0.2):
    """Split the page into text-line bands with a horizontal projection profile.

    Arabic text has a strong peak at each baseline. Peaks above ``peak_frac`` x the
    highest one are taken as baselines (at least ``min_sep`` rows apart) and lines are
    cut at the emptiest row between neighbouring baselines (ascenders/descenders of
    adjacent lines often overlap, so a simple "empty row" rule fails). Returns (y0, y1) bands."""
    prof = (mask > 0).sum(1).astype(float)
    if prof.max() == 0:
        return []
    sm = np.convolve(prof, np.ones(5) / 5, mode="same")
    rows = np.nonzero(prof)[0]
    top, bot = rows[0], rows[-1] + 1
    if min_sep is None:
        min_sep = max(8, (bot - top) // 12)
    cand = [y for y in range(1, len(sm) - 1)
            if sm[y] >= sm[y - 1] and sm[y] >= sm[y + 1] and sm[y] > peak_frac * sm.max()]
    peaks = []
    for y in sorted(cand, key=lambda y: -sm[y]):  # strongest first, non-max suppression
        if all(abs(y - q) >= min_sep for q in peaks):
            peaks.append(y)
    peaks.sort()
    # Two peaks are separate lines only if the profile drops deeply between them.
    kept = peaks[:1]
    for q in peaks[1:]:
        p = kept[-1]
        if sm[p:q].min() < valley_frac * min(sm[p], sm[q]):
            kept.append(q)
        elif sm[q] > sm[p]:
            kept[-1] = q
    cuts = [top] + [p + int(np.argmin(sm[p:q])) for p, q in zip(kept, kept[1:])] + [bot]
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]


def order(boxes, bands=None):
    """Assign characters to text lines and sort each line right-to-left."""
    if not bands:
        bands = [(min(b.y0 for b in boxes), max(b.y1 for b in boxes))] if boxes else []
    lines = [[] for _ in bands]
    for b in boxes:
        cy = (b.y0 + b.y1) / 2
        i = min(range(len(bands)), key=lambda k: 0 if bands[k][0] <= cy < bands[k][1]
                else min(abs(cy - bands[k][0]), abs(cy - bands[k][1])))
        lines[i].append(b)
    return [sorted(ln, key=lambda b: -b.x1) for ln in lines if ln]


def segment(img, **kw):
    """Image -> (ink mask, list of lines, each a right-to-left list of character boxes).

    Components are first assigned to text lines (projection profile), then grouped
    into characters within each line, so dots never merge across lines."""
    mask = binarize(img, **kw)
    comps = components(mask)
    bands = text_lines(mask)
    lines = order(comps, bands)
    return mask, [sorted(group(ln), key=lambda b: -b.x1) for ln in lines]


def to_model_input(mask, box, size=32, margin=0.12, target_ink=0.08):
    """Crop one character from the ink mask and normalise it like the training images.

    ``target_ink`` is roughly the fraction of lit pixels in AHCD/Hijja images; thin
    strokes from high-resolution photos are dilated towards it (heuristic).
    """
    crop = mask[box.y0:box.y1, box.x0:box.x1]
    s = int(max(box.w, box.h) * (1 + 2 * margin)) + 1
    canvas = np.zeros((s, s), np.uint8)
    oy, ox = (s - box.h) // 2, (s - box.w) // 2
    canvas[oy:oy + box.h, ox:ox + box.w] = crop
    small = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    k = np.ones((2, 2), np.uint8)
    for _ in range(3):
        if (small > 64).mean() >= target_ink:
            break
        small = cv2.dilate(small, k)
    return small
