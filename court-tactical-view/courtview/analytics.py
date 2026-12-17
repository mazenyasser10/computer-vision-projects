"""Broadcast-style graphics on the top-down court: heatmaps, movement trails,
pass maps, per-player running stats and an on-floor heatmap overlay drawn
back into the camera view."""
import cv2
import numpy as np

from .render import apply_h, court_to_canvas

TEAM_DRAW = [(70, 70, 235), (235, 150, 60)]  # BGR for team 0 / team 1 graphics


def dark_board(template, ppm=30, margin=1.5, line=(235, 235, 235)):
    """Dark broadcast-style court diagram; returns (image, S, line_layer_mask)."""
    S, (w, h) = court_to_canvas(template, ppm, margin)
    img = np.full((h, w, 3), (28, 24, 22), np.uint8)
    corners = apply_h(S, template.corners()).astype(np.int32)
    cv2.fillPoly(img, [corners], (48, 42, 38))
    lines = np.zeros((h, w), np.uint8)
    for pl in template.polylines():
        p = np.round(apply_h(S, pl) * 16).astype(np.int32)
        cv2.polylines(lines, [p], False, 255, max(1, ppm // 15), cv2.LINE_AA, shift=4)
    return img, S, lines


def _put_lines(img, lines, color=(235, 235, 235), alpha=0.85):
    a = (lines.astype(np.float32) / 255 * alpha)[..., None]
    return (img * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


def density(points_m, S, size, sigma_m=1.1, ppm=30):
    """Smoothed occupancy density on the board canvas (float32, max 1)."""
    w, h = size
    acc = np.zeros((h, w), np.float32)
    px = apply_h(S, points_m)
    ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    np.add.at(acc, (px[ok, 1].astype(int), px[ok, 0].astype(int)), 1.0)
    acc = cv2.GaussianBlur(acc, (0, 0), sigma_m * ppm)
    return acc / max(acc.max(), 1e-9)


def colorize(dens, cmap=cv2.COLORMAP_INFERNO, gamma=0.6, max_alpha=0.85, floor=0.04):
    """Colour image + per-pixel alpha for a density map."""
    d = np.clip(dens, 0, 1) ** gamma
    col = cv2.applyColorMap((d * 255).astype(np.uint8), cmap)
    alpha = np.clip((d - floor) / (1 - floor), 0, 1) * max_alpha
    return col, alpha


def blend(base, col, alpha):
    a = alpha[..., None].astype(np.float32)
    return (base.astype(np.float32) * (1 - a) + col.astype(np.float32) * a).astype(np.uint8)


def heatmap_board(template, points_m, title=None, ppm=30, cmap=cv2.COLORMAP_INFERNO):
    img, S, lines = dark_board(template, ppm)
    h, w = img.shape[:2]
    col, a = colorize(density(points_m, S, (w, h), ppm=ppm), cmap)
    out = _put_lines(blend(img, col, a), lines)
    if title:
        _caption(out, title)
    return out


def _caption(img, text, org=(10, 24), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _gradient_polyline(img, pts, color, thick=2, fade=0.25):
    """Trail that brightens from old (faint) to recent (full colour)."""
    n = len(pts)
    bg = np.array((40, 40, 40), np.float32)
    for i in range(1, n):
        u = fade + (1 - fade) * i / (n - 1)
        c = tuple(int(v) for v in bg * (1 - u) + np.array(color, np.float32) * u)
        cv2.line(img, tuple(pts[i - 1]), tuple(pts[i]), c, thick, cv2.LINE_AA)


def trails_board(template, positions, teams, labels=None, frames=None, ppm=30,
                 passes=None, title=None, holder=None, base=None):
    """Movement trails of every player (frames = slice of time to draw), the
    pass map on top and each player's final position as a labelled disc.
    base: draw on this board image (e.g. a heatmap) instead of a plain one."""
    img, S, lines = dark_board(template, ppm)
    img = _put_lines(img, lines, alpha=0.55) if base is None else base.copy()
    P = positions if frames is None else positions[frames]
    for i in range(P.shape[1]):
        px = np.round(apply_h(S, P[:, i])).astype(np.int32)
        _gradient_polyline(img, px, TEAM_DRAW[teams[i]], 2)
    if passes:
        for n, ps in enumerate(passes, 1):
            a = apply_h(S, ps["from_m"])[0]
            b = apply_h(S, ps["to_m"])[0]
            _dashed_arrow(img, a, b, (255, 255, 255))
            mid = ((a + b) / 2).astype(int)
            cv2.circle(img, tuple(mid), 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(img, str(n), (int(mid[0]) - 4, int(mid[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    for i in range(P.shape[1]):
        x, y = np.round(apply_h(S, P[-1, i])[0]).astype(int)
        cv2.circle(img, (x, y), 9, TEAM_DRAW[teams[i]], -1, cv2.LINE_AA)
        ring = (0, 215, 255) if holder is not None and holder == i else (255, 255, 255)
        cv2.circle(img, (x, y), 9, ring, 2, cv2.LINE_AA)
        if labels is not None:
            cv2.putText(img, str(labels[i]), (x - 5, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (255, 255, 255), 1, cv2.LINE_AA)
    if title:
        _caption(img, title)
    return img


def _dashed_arrow(img, a, b, color, dash=9, gap=6, thick=2):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    if L < 1:
        return
    u = (b - a) / L
    s = 0.0
    while s < L - 12:
        e = min(s + dash, L - 12)
        cv2.line(img, tuple(np.round(a + u * s).astype(int)), tuple(np.round(a + u * e).astype(int)),
                 color, thick, cv2.LINE_AA)
        s += dash + gap
    cv2.arrowedLine(img, tuple(np.round(b - u * 16).astype(int)), tuple(np.round(b).astype(int)),
                    color, thick, cv2.LINE_AA, tipLength=0.9)


def running_stats(positions, fps, max_speed=8.5):
    """Distance covered (m), mean and top speed (km/h) per player.

    Top speed is the 95th percentile of the smoothed per-frame speed, so a
    single tracking jump does not count as a sprint; steps faster than any
    human (max_speed m/s) are dropped from the distance.
    """
    step = np.linalg.norm(np.diff(positions, axis=0), axis=2)  # (T-1, N)
    sp = step * fps
    step = np.where(sp > max_speed, 0, step)
    k = np.ones(5) / 5
    sp_s = np.stack([np.convolve(sp[:, i], k, "same") for i in range(sp.shape[1])], 1)
    dist = step.sum(0)
    secs = len(step) / fps
    return [{"distance_m": float(d), "mean_kmh": float(d / secs * 3.6),
             "top_kmh": float(np.percentile(np.clip(s, 0, max_speed), 95) * 3.6)}
            for d, s in zip(dist, sp_s.T)]


def stats_panel(stats, teams, labels, width=360, team_names=("Red", "Blue")):
    rows = len(stats) + 2
    h = 26 * rows + 10
    img = np.full((h, width, 3), (28, 24, 22), np.uint8)
    hdr = ["player", "dist m", "avg km/h", "top km/h"]
    xs = [12, 120, 200, 285]
    for x, t in zip(xs, hdr):
        cv2.putText(img, t, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.line(img, (8, 32), (width - 8, 32), (90, 90, 90), 1)
    order = sorted(range(len(stats)), key=lambda i: (teams[i], -stats[i]["distance_m"]))
    for r, i in enumerate(order):
        y = 54 + 26 * r
        cv2.circle(img, (20, y - 5), 7, TEAM_DRAW[teams[i]], -1, cv2.LINE_AA)
        vals = [f"{team_names[teams[i]]} {labels[i]}", f"{stats[i]['distance_m']:.0f}",
                f"{stats[i]['mean_kmh']:.1f}", f"{stats[i]['top_kmh']:.1f}"]
        for j, (x, t) in enumerate(zip(xs, vals)):
            cv2.putText(img, t, (x + (18 if j == 0 else 0), y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return img


def floor_overlay(frame, H, template, points_m, fg_mask=None, ppm=30,
                  cmap=cv2.COLORMAP_INFERNO, max_alpha=0.6):
    """Draw a heatmap onto the court floor in the camera view (telestration).

    The density is built on the top-down board and warped into the image
    with H; pixels in fg_mask (the players) stay on top, as in TV graphics.
    """
    S, size = court_to_canvas(template, ppm)
    col, a = colorize(density(points_m, S, size, ppm=ppm), cmap, max_alpha=max_alpha)
    M = H @ np.linalg.inv(S)
    h, w = frame.shape[:2]
    col_i = cv2.warpPerspective(col, M, (w, h), flags=cv2.INTER_LINEAR)
    a_i = cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_LINEAR)
    if fg_mask is not None:
        a_i[cv2.dilate(fg_mask, np.ones((3, 3), np.uint8)) > 0] = 0
    return blend(frame, col_i, a_i)


def floor_trails(frame, H, positions, teams, fg_mask=None, thick=3):
    """Recent movement trails painted on the floor in the camera view."""
    out = frame.copy()
    layer = np.zeros_like(frame)
    a = np.zeros(frame.shape[:2], np.float32)
    for i in range(positions.shape[1]):
        px = np.round(apply_h(H, positions[:, i])).astype(np.int32)
        n = len(px)
        for k in range(1, n):
            u = k / max(n - 1, 1)
            cv2.line(layer, tuple(px[k - 1]), tuple(px[k]), TEAM_DRAW[teams[i]], thick, cv2.LINE_AA)
            cv2.line(a, tuple(px[k - 1]), tuple(px[k]), 0.25 + 0.65 * u, thick, cv2.LINE_AA)
    if fg_mask is not None:
        a[cv2.dilate(fg_mask, np.ones((3, 3), np.uint8)) > 0] = 0
    return blend(out, layer, a)
