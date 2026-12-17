"""Player and ball tracking from a fixed camera, in court metres.

Steps per clip:
1. background = per-pixel median of frames spread over the clip (players
   move, the court does not), which also gives a clean plate for automatic
   court calibration;
2. foreground = colour difference to the background;
3. the two team colours are learned by k-means on foreground pixels (Lab);
   each foreground pixel is labelled with a team, so a defender standing in
   front of an attacker still gives two separate blobs;
4. the foot point of each blob (bottom centre) is mapped to the court with
   H^-1, and a constant-velocity tracker per team links detections over
   time (greedy nearest-neighbour in metres, tracks coast through
   occlusions);
5. the ball is found by colour in the foreground; the attacking player
   whose silhouette contains it is the holder, and a change of holder
   between team mates is a pass.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .render import apply_h


def median_background(frames, n=25):
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    return np.median(np.stack([frames[i] for i in idx]), axis=0).astype(np.uint8)


def foreground_mask(frame, bg, thresh=40):
    d = cv2.absdiff(frame, bg).max(axis=2)
    m = (d > thresh).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def ball_mask(frame, fg):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (5, 170, 150), (22, 255, 255))
    return cv2.bitwise_and(m, fg)


def learn_team_colours(frames, bg, n=15, seed=0):
    """Two kit colours (Lab centres) from foreground pixels of sampled frames."""
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    px = []
    for i in idx:
        fg = foreground_mask(frames[i], bg)
        fg[ball_mask(frames[i], fg) > 0] = 0
        lab = cv2.cvtColor(frames[i], cv2.COLOR_BGR2LAB)
        px.append(lab[fg > 0])
    px = np.concatenate(px).astype(np.float32)
    rng = np.random.default_rng(seed)
    if len(px) > 20000:
        px = px[rng.choice(len(px), 20000, replace=False)]
    # 3 clusters: two kits + skin/heads; keep the two largest chroma-distinct ones
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, lab_ids, centres = cv2.kmeans(px, 3, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab_ids.ravel(), minlength=3)
    order = np.argsort(-counts)
    return centres[order[:2]]


@dataclass
class Detection:
    team: int
    foot_px: np.ndarray
    court: np.ndarray
    bbox: tuple  # x, y, w, h


def detect(frame, bg, H_inv, team_lab, min_area=40, max_dist=30.0):
    fg = foreground_mask(frame, bg)
    bm = ball_mask(frame, fg)
    fg[bm > 0] = 0
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    # chroma (a*, b*) decides the kit; lightness is left out because it varies
    # with the arena lighting across the frame
    d = np.stack([np.linalg.norm(lab[..., 1:] - c[1:], axis=2) for c in team_lab])
    team_of = d.argmin(0)
    ok = d.min(0) < max_dist
    dets = []
    k = np.ones((3, 3), np.uint8)
    for t in range(2):
        m = ((fg > 0) & ok & (team_of == t)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            if area < min_area:
                continue
            ys, xs = np.nonzero(lbl[y:y + h, x:x + w] == j)
            bottom = ys >= h - max(2, h // 8)
            foot = np.array([x + xs[bottom].mean(), y + h - 0.5])
            dets.append(Detection(t, foot, apply_h(H_inv, foot)[0], (x, y, w, h)))
    # ball: largest orange blob
    n, _, stats, cents = cv2.connectedComponentsWithStats(bm)
    ball = None
    if n > 1:
        j = 1 + int(np.argmax(stats[1:, 4]))
        if stats[j, 4] >= 4:
            ball = cents[j]
    return dets, ball


@dataclass
class Track:
    team: int
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    bbox: tuple = (0, 0, 0, 0)
    missed: int = 0
    history: list = field(default_factory=list)  # court positions per frame


def _assign(tracks, dets, gate):
    """Greedy nearest-neighbour matching on predicted court positions."""
    pairs = []
    for i, tr in enumerate(tracks):
        pred = tr.pos + tr.vel
        for j, de in enumerate(dets):
            dist = np.linalg.norm(pred - de.court)
            if dist < gate * (1 + 0.5 * min(tr.missed, 4)):
                pairs.append((dist, i, j))
    pairs.sort()
    used_t, used_d, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_t or j in used_d:
            continue
        used_t.add(i)
        used_d.add(j)
        out[i] = j
    return out


@dataclass
class TrackResult:
    tracks: list  # Track, 5 per team in order team 0 then team 1
    ball_px: list  # per frame, None or (x, y)
    holder: np.ndarray  # per frame track index or -1
    attack_team: int
    passes: list
    fps: float

    def positions(self, smooth=5):
        """(T, N, 2) court positions, lightly smoothed with a moving average."""
        P = np.stack([np.array(t.history) for t in self.tracks], 1)
        if smooth > 1:
            k = np.ones(smooth) / smooth
            pad = smooth // 2
            Pp = np.pad(P, ((pad, pad), (0, 0), (0, 0)), mode="edge")
            P = np.stack([[np.convolve(Pp[:, i, a], k, "valid") for a in range(2)]
                          for i in range(P.shape[1])], 0).transpose(2, 0, 1)
        return P


def track_clip(frames, H, players_per_team=5, fps=10.0, gate=1.2, share=1.0, bg=None,
               court_size=None):
    """Track both teams and the ball through a clip filmed by a static camera."""
    bg = median_background(frames) if bg is None else bg
    H_inv = np.linalg.inv(H)
    team_lab = learn_team_colours(frames, bg)
    tracks = []
    ball_px = []
    contains = []  # per frame: list of track indices whose box holds the ball
    for k, fr in enumerate(frames):
        dets, ball = detect(fr, bg, H_inv, team_lab)
        if court_size is not None:
            L, W = court_size
            dets = [d for d in dets if -1.5 < d.court[0] < L + 1.5 and -1.5 < d.court[1] < W + 1.5]
        for team in (0, 1):
            td = [d for d in dets if d.team == team]
            mine = [t for t in tracks if t.team == team]
            match = _assign(mine, td, gate)
            for i, tr in enumerate(mine):
                if i in match:
                    de = td[match[i]]
                    new = de.court
                    tr.vel = 0.6 * tr.vel + 0.4 * (new - tr.pos) if tr.history else tr.vel
                    tr.pos, tr.bbox, tr.missed = new, de.bbox, 0
                else:
                    pred = tr.pos + tr.vel
                    # two team mates overlapping give one blob: let the
                    # unmatched track share a nearby detection instead of
                    # drifting on its own prediction
                    near = [d for d in td if np.linalg.norm(d.court - pred) < share]
                    if near:
                        de = min(near, key=lambda d: np.linalg.norm(d.court - pred))
                        tr.pos = 0.5 * pred + 0.5 * de.court
                        tr.vel *= 0.8
                    else:
                        tr.pos = pred
                        tr.vel *= 0.7
                    tr.missed += 1
            free = [j for j in range(len(td)) if j not in match.values()]
            # spawn tracks until the roster is full; otherwise re-seed the
            # longest-lost track with an unexplained detection
            free.sort(key=lambda j: -td[j].bbox[3])
            for j in free:
                if len(mine) < players_per_team:
                    tr = Track(team, td[j].court.copy(), bbox=td[j].bbox)
                    tr.history = [td[j].court.copy()] * k
                    tracks.append(tr)
                    mine.append(tr)
                else:
                    lost = max(mine, key=lambda t: t.missed)
                    if lost.missed >= 3:
                        lost.pos, lost.vel, lost.bbox, lost.missed = td[j].court.copy(), np.zeros(2), td[j].bbox, 0
        for tr in tracks:
            tr.history.append(tr.pos.copy())
        ball_px.append(ball)
        inside = []
        if ball is not None:
            for tr in tracks:
                x, y, w, h = tr.bbox
                if tr.missed == 0 and x - 0.4 * w <= ball[0] <= x + 1.4 * w and y <= ball[1] <= y + h:
                    inside.append(tr)
        contains.append(inside)

    tracks.sort(key=lambda t: t.team)  # stable: team 0 first, spawn order kept
    index = {id(t): i for i, t in enumerate(tracks)}
    inside = [[index[id(t)] for t in c] for c in contains]
    holder, attack, passes = holder_and_passes(tracks, ball_px, inside, fps)
    return TrackResult(tracks, ball_px, holder, attack, passes, fps), bg


def holder_and_passes(tracks, ball_px, inside, fps, min_hold=3, min_flight=2, min_pass_m=2.5):
    """Ball holder per frame (track index or -1) and the passes between team mates."""
    T = len(ball_px)
    votes = np.zeros(2)
    for c in inside:
        for i in c:
            votes[tracks[i].team] += 1
    attack = int(np.argmax(votes))
    holder = np.full(T, -1)
    for k, c in enumerate(inside):
        c = [i for i in c if tracks[i].team == attack]
        if not c:
            continue
        bx, by = ball_px[k]

        def score(i):
            x, y, w, h = tracks[i].bbox
            return abs(bx - (x + w / 2)) / max(w, 1)
        holder[k] = min(c, key=score)
    # remove flicker: a holder must hold for min_hold frames in a row
    clean = np.full(T, -1)
    k = 0
    while k < T:
        j = k
        while j < T and holder[j] == holder[k]:
            j += 1
        if holder[k] >= 0 and j - k >= min_hold:
            clean[k:j] = holder[k]
        k = j
    # a pass = the ball leaves one attacker, is free for a moment, and lands
    # with another one some distance away; a direct hand-over between two
    # overlapping silhouettes is more often a tracking mix-up than a pass
    passes = []
    last, last_end = -1, -1
    for k in range(T):
        h = clean[k]
        if h >= 0:
            if last >= 0 and h != last:
                gap = k - last_end - 1
                dist = np.linalg.norm(tracks[h].history[k] - tracks[last].history[last_end])
                if gap >= min_flight and dist >= min_pass_m:
                    passes.append({"t_release": (last_end + 1) / fps, "t_catch": k / fps,
                                   "passer": int(last), "receiver": int(h)})
            last, last_end = h, k
    return clean, attack, passes
