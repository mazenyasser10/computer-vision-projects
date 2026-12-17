#!/usr/bin/env python3
"""Regenerate the README figures in docs/ (synthetic scene + CC0 real photo)."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from courtview.calibrate import homography_from_points
from courtview.pipeline import CourtView, calibrate, render_outputs
from courtview.synth import render_scene
from courtview.templates import get_template


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def fit_w(img, w):
    return cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)


def row(a, b):
    h = max(a.shape[0], b.shape[0])
    pad = lambda m: cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    return np.hstack([pad(a), pad(b)])


def synthetic_figure(out):
    t = get_template("basketball")
    img, H, players = render_scene(t, seed=1000)
    view = calibrate(img, t)
    feet = np.array([p["foot_px"] for p in players])
    labels = [("ball" if p["team"] == "ball" else f"{'AB'[p['team']]}{i}") for i, p in enumerate(players)]
    outs, _ = render_outputs(img, t, view, feet, labels)
    lm = cv2.cvtColor(view.debug["line_mask"], cv2.COLOR_GRAY2BGR)
    w = 640
    top = row(fit_w(label(img, "1. input (synthetic)"), w), fit_w(label(lm, "2. line mask"), w))
    mid = row(fit_w(label(outs["overlay"], "3. template fitted (H)"), w),
              fit_w(label(outs["warp"], "4. photo warped top-down"), w))
    tac = fit_w(label(outs["tactical"], "5. tactical board + projected positions"), w)
    fig = np.vstack([top, mid, row(tac, np.zeros((10, w, 3), np.uint8))])
    cv2.imwrite(str(out / "pipeline_synthetic.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 85])


def real_figure(out, data):
    items = json.loads(Path("samples/real_images.json").read_text())
    it = next(i for i in items if i["file"].startswith("Capital_One"))  # CC0 photo
    img = cv2.imread(str(Path(data) / it["file"]))
    if img is None:
        print("real photo missing, run download_samples.py first")
        return
    t = get_template(it["court"])
    H = homography_from_points([k["court"] for k in it["keypoints"]], [k["px"] for k in it["keypoints"]])
    pos = it["positions_px"]
    outs, _ = render_outputs(img, t, CourtView(H, {}, {}), np.array(list(pos.values())), list(pos.keys()))
    crop = outs["overlay"][520:820, 380:920]
    for name, (x, y) in pos.items():
        cv2.circle(crop, (int(x - 380), int(y - 520)), 4, (0, 0, 255), -1)
    w = 640
    fig = np.vstack([fit_w(label(crop, "real photo (CC0), 6 clicked keypoints"), w),
                     fit_w(label(outs["tactical"], "tactical board: players + refs"), w)])
    cv2.imwrite(str(out / "real_capital_one_manual.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 85])


def play_figures(out, seed=1):
    """Heatmaps / trails / stats summary, the on-floor overlay and a GIF of a
    simulated possession (track_play.py --synthetic)."""
    tmp = Path("outputs/play_fig")
    subprocess.run([sys.executable, "track_play.py", "--synthetic", str(seed), "--out", str(tmp)], check=True)
    rd = lambda n: cv2.imread(str(tmp / f"{n}.jpg"))
    a, b, c, st = rd("heatmap_attack"), rd("heatmap_defence"), rd("trails_passes"), rd("stats")
    st = cv2.copyMakeBorder(st, 0, c.shape[0] - st.shape[0], 0, c.shape[1] - st.shape[1],
                            cv2.BORDER_CONSTANT, value=(28, 24, 22))
    fig = np.vstack([np.hstack([a, b]), np.hstack([c, st])])
    cv2.imwrite(str(out / "play_heatmaps.jpg"), fit_w(fig, 1400), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(out / "play_broadcast.jpg"), fit_w(rd("broadcast_overlay"), 960),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    pal = "fps=8,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "3", "-t", "16", "-i", str(tmp / "play.mp4"),
                    "-vf", pal, str(out / "play.gif")], check=True)


if __name__ == "__main__":
    out = Path("docs")
    out.mkdir(exist_ok=True)
    synthetic_figure(out)
    real_figure(out, "data/real")
    play_figures(out)
    print("figures written to docs/")
