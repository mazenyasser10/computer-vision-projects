"""Animated crowd heat-map with crowd motion and per-zone alarms.

    python flow_heatmap.py --video assets/demo_inputs/vtest.avi \
        --zones assets/zones/vtest_zones.json --weights outputs/cnn/light_partA.pt \
        --px-per-m-top 15 --px-per-m-bottom 84 --calibrated

For every sampled frame the density estimator gives a density map. The script then

1. smooths it over time into a live heat-map that fades instead of flickering,
2. measures crowd motion with dense optical flow and draws one arrow per grid
   cell where people are walking,
3. sums the density inside each named zone and runs a zone alarm with a dwell
   time and hysteresis (WATCH near the limit, ALERT after a few seconds over it),
4. draws a side panel with each zone's fill level and its recent history.

It writes an MP4 and a GIF of the dashboard, a CSV with every zone reading, a JSON
alert log, a timeline chart, and a "dwell" map of where people spent the most time.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from crowd.estimators import load_estimator
from crowd.safety import analyse
from crowd.zones import (ALERT, STATE_BGR, STATE_NAMES, HeatMemory, ZoneAlarm, crowd_flow, load_zones,
                         median_background, read_zones, remove_static, zone_areas_m2, zone_masks)
from infer import add_safety_args, config_from_args
from monitor_video import video_frames

PANEL_W = 380
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put(img, text, org, scale, color, thick=1, outline=True):
    """Text with a dark outline so it reads over video. The outline is the text's
    own mask grown by a few pixels, so it lines up exactly with the letters."""
    if outline:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
        pad = thick + 3
        x0, y0 = max(org[0] - pad, 0), max(org[1] - th - pad, 0)
        x1, y1 = min(org[0] + tw + pad, img.shape[1]), min(org[1] + base + pad, img.shape[0])
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.putText(mask, text, (org[0] - x0, org[1] - y0), FONT, scale, 255, thick, cv2.LINE_AA)
        mask = cv2.dilate(mask, np.ones((2 * thick + 1, 2 * thick + 1), np.uint8))
        img[y0:y1, x0:x1][mask > 96] = 0
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def heat_overlay(frame, ppm2, vmax):
    """Turbo colour map over the crowd, transparent where nobody is."""
    norm = np.clip(ppm2 / vmax, 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (0.65 * np.clip(norm * 2.5, 0, 1))[:, :, None]
    return (frame * (1 - alpha) + heat * alpha).astype(np.uint8)


def draw_zones(img, zones, states, pulse):
    over = img.copy()
    for z, s in zip(zones, states):
        if s == ALERT:
            cv2.fillPoly(over, [z.polygon], STATE_BGR[ALERT])
    a = 0.18 + 0.17 * pulse
    img[:] = cv2.addWeighted(over, a, img, 1 - a, 0)
    for z, s in zip(zones, states):
        cv2.polylines(img, [z.polygon], True, STATE_BGR[s], 3 if s == ALERT else 2, cv2.LINE_AA)
        x, y = z.polygon.min(axis=0)
        _put(img, z.name, (int(x) + 6, int(y) + 20), 0.55, STATE_BGR[s], 2)


def draw_flow(img, arrows, fps, scale_s=1.0):
    """One arrow per cell; its length is how far the crowd moves in `scale_s` seconds."""
    for x, y, dx, dy, _ in arrows:
        end = (int(x + dx * fps * scale_s), int(y + dy * fps * scale_s))
        if np.hypot(end[0] - x, end[1] - y) < 8:
            continue
        cv2.arrowedLine(img, (int(x), int(y)), end, (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(img, (int(x), int(y)), end, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)


def _text(img, text, org, scale, color, thick=1):
    _put(img, text, org, scale, color, thick, outline=False)


def draw_panel(h, zones, readings, states, history, t, total, window_s):
    p = np.full((h, PANEL_W, 3), 24, np.uint8)
    worst = max(states) if states else 0
    _text(p, f"t = {t:5.1f} s", (16, 32), 0.7, (255, 255, 255), 2)
    _text(p, f"in view ~{total:.0f} people", (16, 60), 0.55, (200, 200, 200))
    cv2.rectangle(p, (PANEL_W - 130, 14), (PANEL_W - 14, 44), STATE_BGR[worst], -1)
    cv2.putText(p, STATE_NAMES[worst], (PANEL_W - 122, 37), FONT, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    card_h = min(150, (h - 80) // max(len(zones), 1))
    for i, (z, r, s) in enumerate(zip(zones, readings, states)):
        y0 = 80 + i * card_h
        cv2.line(p, (12, y0), (PANEL_W - 12, y0), (60, 60, 60), 1)
        _text(p, z.name, (16, y0 + 24), 0.6, (255, 255, 255), 2)
        _text(p, STATE_NAMES[s], (PANEL_W - 100, y0 + 24), 0.55, STATE_BGR[s], 2)
        val = f"{r.value:.1f} / {z.limit:g} {z.unit}" if z.unit == "p/m2" else f"{r.value:.1f} / {z.limit:g} people"
        _text(p, val + f"   ({r.ppm2:.2f} p/m2)" if z.unit == "people" else val, (16, y0 + 46), 0.45, (210, 210, 210))
        # fill bar, with a tick at the limit (the bar spans 0..1.5x the limit)
        bx0, bx1, by = 16, PANEL_W - 16, y0 + 56
        cv2.rectangle(p, (bx0, by), (bx1, by + 12), (55, 55, 55), -1)
        fx = bx0 + int((bx1 - bx0) * min(r.fill / 1.5, 1.0))
        cv2.rectangle(p, (bx0, by), (fx, by + 12), STATE_BGR[s], -1)
        lx = bx0 + int((bx1 - bx0) / 1.5)
        cv2.line(p, (lx, by - 3), (lx, by + 15), (255, 255, 255), 2)
        # sparkline of the last `window_s` seconds
        sy0, sy1 = by + 22, y0 + card_h - 10
        if sy1 - sy0 > 10 and len(history[i]) > 1:
            ts = np.array([q[0] for q in history[i]]); vs = np.array([q[1] for q in history[i]])
            xs = bx1 - (t - ts) / window_s * (bx1 - bx0)
            top = 1.5 * z.limit
            ys = sy1 - np.clip(vs / top, 0, 1) * (sy1 - sy0)
            ly = int(sy1 - (sy1 - sy0) / 1.5)
            cv2.line(p, (bx0, ly), (bx1, ly), (90, 90, 160), 1, cv2.LINE_AA)
            cv2.polylines(p, [np.c_[xs, ys].astype(np.int32)], False, (230, 230, 230), 1, cv2.LINE_AA)
    _text(p, f"bars: 0 to 1.5x limit (white tick)  |  lines: last {window_s:.0f} s", (12, h - 12), 0.38, (150, 150, 150))
    return p


def plot_timeline(rows, zones, alerts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(zones), 1, figsize=(9, 1.9 * len(zones) + 0.6), sharex=True, squeeze=False)
    t = np.array([r["t"] for r in rows])
    for ax, z in zip(axes[:, 0], zones):
        v = np.array([r[f"{z.name}:value"] for r in rows])
        st = [r[f"{z.name}:state"] for r in rows]
        ax.plot(t, v, color="#1f4e79", lw=1.8)
        ax.axhline(z.limit, color="#c0392b", ls="--", lw=1, label=f"limit {z.limit:g} {z.unit}")
        for ti, s in zip(t, st):
            if s == "ALERT":
                ax.axvspan(ti - 0.1, ti + 0.1, color="#c0392b", alpha=0.15, lw=0)
            elif s == "WATCH":
                ax.axvspan(ti - 0.1, ti + 0.1, color="#e0a800", alpha=0.10, lw=0)
        ax.set_ylabel(z.unit); ax.set_title(z.name, loc="left", fontsize=10)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("time (s)   shaded: amber = WATCH, red = ALERT")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def save_gif(frames, path, width, fps):
    from PIL import Image

    imgs = []
    for f in frames:
        h, w = f.shape[:2]
        small = cv2.resize(f, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        imgs.append(Image.fromarray(small[:, :, ::-1]).quantize(colors=96, method=Image.Quantize.MEDIANCUT))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--zones", required=True, help="JSON file with named zone polygons and limits")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sample-fps", type=float, default=5.0, help="frames analysed per second of video")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds over the limit before ALERT")
    ap.add_argument("--half-life", type=float, default=1.0, help="heat-map fade, seconds")
    ap.add_argument("--history", type=float, default=30.0, help="seconds shown in the sparklines")
    ap.add_argument("--heat-max", type=float, default=None,
                    help="people/m² shown at the top of the colour scale (default: lowest zone limit in p/m², "
                         "else the caution threshold)")
    ap.add_argument("--display-width", type=int, default=960, help="video part of the dashboard")
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gif-range", type=float, nargs=2, metavar=("T0", "T1"),
                    help="only put this time range in the GIF (keeps the file small)")
    ap.add_argument("--static-frames", type=int, default=40,
                    help="frames spread over the clip for the empty-scene background (0 = no correction)")
    ap.add_argument("--out", default="outputs/flow")
    add_safety_args(ap)
    args = ap.parse_args()

    est = load_estimator(args.weights)
    cfg = config_from_args(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(args.video).stem}_{est.name}"

    cap = cv2.VideoCapture(args.video)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    zones = load_zones(args.zones, (vw, vh))
    masks = zone_masks(zones, (vh, vw))
    areas = zone_areas_m2(masks, cfg)
    alarms = [ZoneAlarm(z.limit, hold_s=args.hold) for z in zones]
    history = [deque() for _ in zones]
    memory = HeatMemory(args.half_life)
    flow_fps = min(args.sample_fps, src_fps)

    static, bg = None, None
    if args.static_frames:
        cap = cv2.VideoCapture(args.video)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        picks = []
        for i in np.linspace(0, n - 1, args.static_frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                picks.append(f)
        cap.release()
        bg = median_background(picks)
        static = est.density(bg)
        print(f"empty-scene density: {static.sum():.1f} people-equivalents removed from every frame")

    ppm2_limits = [z.limit_ppm2 for z in zones if z.limit_ppm2 is not None]
    heat_max = args.heat_max or (min(ppm2_limits) if ppm2_limits else cfg.caution_ppm2)
    s = args.display_width / vw
    disp_zones = [type(z)(z.name, z.polygon * s, z.limit_ppm2, z.limit_people) for z in zones]
    rows, writer, gif_frames, prev_gray, background = [], None, [], None, [] if bg is None else [bg]
    for t, frame in video_frames(args.video, args.sample_fps):
        density = remove_static(est.density(frame), static)
        live = memory.update(t, density)
        rep = analyse(live, cfg)
        readings = read_zones(live, zones, masks, areas)
        states = [a.update(t, r.value) for a, r in zip(alarms, readings)]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        arrows = crowd_flow(prev_gray, gray, density) if prev_gray is not None else []
        prev_gray = gray
        if bg is None and len(background) < 60 and int(t * args.sample_fps) % 4 == 0:
            background.append(frame)
        for hq, r in zip(history, readings):
            hq.append((t, r.value))
            while hq and t - hq[0][0] > args.history:
                hq.popleft()

        dh = int(round(vh * s))
        view = cv2.resize(frame, (args.display_width, dh), interpolation=cv2.INTER_CUBIC)
        ppm2 = cv2.resize(rep.ppm2, (args.display_width, dh), interpolation=cv2.INTER_LINEAR)
        view = heat_overlay(view, ppm2, heat_max)
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * t)
        draw_zones(view, disp_zones, states, pulse)
        draw_flow(view, [(x * s, y * s, dx * s, dy * s, p) for x, y, dx, dy, p in arrows], flow_fps)
        alerting = [z.name for z, st in zip(zones, states) if st == ALERT]
        if alerting:
            msg = "ALERT: " + ", ".join(alerting) + " over limit"
            cv2.rectangle(view, (0, dh - 40), (args.display_width, dh), (30, 30, 170), -1)
            _put(view, msg, (14, dh - 13), 0.75, (255, 255, 255), 2)
        dash = np.hstack([view, draw_panel(dh, zones, readings, states, history, t, rep.count, args.history)])

        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{name}_dashboard.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.sample_fps, (dash.shape[1], dash.shape[0]))
        writer.write(dash)
        if args.gif_range is None or args.gif_range[0] <= t <= args.gif_range[1]:
            gif_frames.append(dash)

        row = {"t": round(t, 2), "total": round(rep.count, 2)}
        for z, r, st in zip(zones, readings, states):
            row[f"{z.name}:count"] = round(r.count, 2)
            row[f"{z.name}:ppm2"] = round(r.ppm2, 3)
            row[f"{z.name}:value"] = round(r.value, 3)
            row[f"{z.name}:state"] = STATE_NAMES[st]
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"t={t:6.1f}s  " + "  ".join(f"{z.name}={r.value:.2f}({STATE_NAMES[st]})"
                                                for z, r, st in zip(zones, readings, states)), flush=True)
    if writer:
        writer.release()

    with open(out / f"{name}_zones.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    alerts = {z.name: [{"t": round(et, 2), "event": ev} for et, ev in a.events] for z, a in zip(zones, alarms)}
    (out / f"{name}_alerts.json").write_text(json.dumps(alerts, indent=1))
    plot_timeline(rows, zones, alerts, out / f"{name}_zone_timeline.png")
    save_gif(gif_frames, out / f"{name}_dashboard.gif", args.gif_width, args.sample_fps)

    # Where did people spend time? Average density over the clip on the median background.
    bg = median_background(background)
    dwell = analyse(memory.dwell, cfg).ppm2
    norm = dwell / max(float(np.percentile(dwell, 99.5)), 1e-6)
    dw = heat_overlay(bg, norm, 1.0)
    for z in zones:
        cv2.polylines(dw, [z.polygon], True, (255, 255, 255), 1, cv2.LINE_AA)
        x, y = z.polygon.min(axis=0)
        _put(dw, z.name, (int(x) + 4, int(y) + 16), 0.45, (255, 255, 255), 1)
    _put(dw, f"where people spent time, {memory.total_t:.0f} s average", (10, 24), 0.6, (255, 255, 255), 2)
    cv2.imwrite(str(out / f"{name}_dwell.jpg"), dw, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps(alerts))


if __name__ == "__main__":
    main()
