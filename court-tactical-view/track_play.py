#!/usr/bin/env python3
"""Track a possession filmed by a fixed camera and draw broadcast-style
graphics on the top-down court: team heatmaps, movement trails, the pass
map, running stats and a heatmap painted onto the floor of the camera view.

Examples
--------
  # simulated possession with ground truth (also prints accuracy)
  python track_play.py --synthetic 0

  # your own clip from a fixed camera; the court is calibrated automatically
  # on the median "clean plate" of the clip, or from the four corners
  python track_play.py clip.mp4 --court basketball
  python track_play.py clip.mp4 --court basketball --corners "40,610;1240,600;905,300;300,305"
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from courtview import analytics as an
from courtview.calibrate import court_error_m, homography_from_points
from courtview.pipeline import calibrate
from courtview.play import render_frames, simulate_play
from courtview.render import apply_h, court_to_canvas
from courtview.templates import TEMPLATES, get_template
from courtview.tracking import foreground_mask, median_background, track_clip


def read_video(path, max_frames=None, step=1):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    k = 0
    while True:
        ok, fr = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        if k % step == 0:
            frames.append(fr)
        k += 1
    return frames, fps / step


def align_to_truth(H_est, H_true, template):
    """Pick the court symmetry that makes H_est agree with H_true (a photo
    cannot tell the two halves apart, so the fit may be mirrored)."""
    pts = template.sample_points(1.0)
    best = min(template.symmetries(),
               key=lambda G: np.linalg.norm(apply_h(H_est @ G, pts) - apply_h(H_true, pts), axis=1).mean())
    return H_est @ best


def match_tracks(P, gt):
    """Track -> true player, by smallest mean distance (greedy)."""
    M = np.linalg.norm(P[:, :, None] - gt[:, None], axis=3).mean(0)
    pairs = sorted((M[i, j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1]))
    ut, ug, mp = set(), set(), {}
    for _, i, j in pairs:
        if i not in ut and j not in ug:
            ut.add(i)
            ug.add(j)
            mp[i] = j
    return mp


def evaluate(res, play, P):
    """Accuracy against the simulator's ground truth."""
    gt = play.pos
    mp = match_tracks(P, gt)
    err = np.stack([np.linalg.norm(P[:, i] - gt[:, mp[i]], axis=1) for i in mp], 1)
    near = np.linalg.norm(P[:, :, None] - gt[:, None], axis=3).min(2)
    h = np.array([mp.get(x, -1) if x >= 0 else -1 for x in res.holder])
    det = [(mp[p["passer"]], mp[p["receiver"]], p["t_catch"]) for p in res.passes]
    true = [(p["passer"], p["receiver"], p["t_catch"]) for p in play.passes]
    used, tp = set(), 0
    for a, b, t in det:
        for j, (ta, tb, tt) in enumerate(true):
            if j not in used and (a, b) == (ta, tb) and abs(t - tt) <= 1.0:
                used.add(j)
                tp += 1
                break
    st_est = an.running_stats(P, play.fps)
    st_true = an.running_stats(gt, play.fps)
    d_err = [abs(st_est[i]["distance_m"] - st_true[mp[i]]["distance_m"]) / st_true[mp[i]]["distance_m"]
             for i in mp]
    return {
        "position_err_median_m": float(np.median(near)),
        "position_err_p95_m": float(np.percentile(near, 95)),
        "id_correct": float((err < 0.75).mean()),
        "holder_agree": float((h == play.holder).mean()),
        "passes_true": len(true), "passes_detected": len(det), "passes_correct": tp,
        "distance_err_median": float(np.median(d_err)),
    }


def label_img(img, text):
    an._caption(img, text)
    return img


def fit_w(img, w):
    return cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="clip from a fixed camera")
    ap.add_argument("--synthetic", type=int, metavar="SEED", help="simulate a possession instead")
    ap.add_argument("--court", default="basketball", choices=sorted(TEMPLATES))
    ap.add_argument("--corners", help="manual calibration: near-left;near-right;far-right;far-left")
    ap.add_argument("--players", type=int, default=5, help="players per team")
    ap.add_argument("--step", type=int, default=1, help="use every n-th video frame")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--out", default="outputs/play")
    ap.add_argument("--no-video", action="store_true", help="skip the mp4 animation")
    a = ap.parse_args()
    if (a.video is None) == (a.synthetic is None):
        ap.error("give a video or --synthetic SEED")

    template = get_template(a.court)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    play = None
    if a.synthetic is not None:
        play = simulate_play(template, seed=a.synthetic)
        frames, fps = list(render_frames(play, seed=a.synthetic)), play.fps
    else:
        frames, fps = read_video(a.video, a.max_frames, a.step)
    print(f"{len(frames)} frames at {fps:.1f} fps")

    bg = median_background(frames)
    if a.corners:
        corners = np.array([[float(v) for v in p.split(",")] for p in a.corners.split(";")])
        H = homography_from_points(template.corners(), corners)
        calib = {"mode": "manual"}
    else:
        view = calibrate(bg, template)  # players are gone from the median plate
        H, calib = view.H, {"mode": "auto", "support": view.info.get("support")}
    if play is not None:
        calib["error_m"] = court_error_m(H, play.H, template, bg.shape)
        H = align_to_truth(H, play.H, template)
        print(f"court calibration error: {calib['error_m']:.3f} m")

    res, bg = track_clip(frames, H, a.players, fps, bg=bg, court_size=(template.length, template.width))
    P = res.positions()
    teams = [t.team for t in res.tracks]
    # number players 1-5 per team, attackers first
    order = {}
    for i, t in enumerate(teams):
        order[i] = sum(1 for j in range(i) if teams[j] == t) + 1
    labels = [order[i] for i in range(len(teams))]
    att = res.attack_team
    tview = [0 if t == att else 1 for t in teams]  # draw attack in red
    names = ("Attack", "Defence")

    # --- graphics
    S, size = court_to_canvas(template, 30)
    heat = [an.heatmap_board(template, P[:, [i for i, t in enumerate(tview) if t == k]].reshape(-1, 2),
                             f"{names[k]} heatmap ({len(P) / fps:.0f} s)") for k in (0, 1)]
    pass_draw = [{"from_m": P[int(round(p["t_release"] * fps)) - 1, p["passer"]],
                  "to_m": P[min(len(P) - 1, int(round(p["t_catch"] * fps))), p["receiver"]]}
                 for p in res.passes]
    trails = an.trails_board(template, P, tview, labels, passes=pass_draw,
                             title=f"Movement trails + {len(pass_draw)} passes")
    stats = an.running_stats(P, fps)
    panel = an.stats_panel(stats, tview, labels, team_names=names)
    k_show = int(len(frames) * 0.8)
    fg = foreground_mask(frames[k_show], bg)
    att_pts = P[:, [i for i, t in enumerate(tview) if t == 0]].reshape(-1, 2)
    tele = an.floor_overlay(frames[k_show], H, template, att_pts, fg)
    tele = an.floor_trails(tele, H, P[max(0, k_show - int(3 * fps)):k_show + 1], tview, fg)
    label_img(tele, "camera view: attack heatmap + last 3 s of trails on the floor")

    for name, img in [("heatmap_attack", heat[0]), ("heatmap_defence", heat[1]),
                      ("trails_passes", trails), ("stats", panel), ("broadcast_overlay", tele)]:
        cv2.imwrite(str(out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    result = {"fps": fps, "frames": len(frames), "calibration": calib, "attack_team": att,
              "players": [{"team": names[tview[i]], "number": labels[i], **stats[i]}
                          for i in range(len(stats))],
              "passes": [{**p, "passer": f"{names[tview[p['passer']]]} {labels[p['passer']]}",
                          "receiver": f"{names[tview[p['receiver']]]} {labels[p['receiver']]}"}
                         for p in res.passes]}
    if play is not None:
        result["accuracy"] = evaluate(res, play, P)
        print(json.dumps(result["accuracy"], indent=1))
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))

    if not a.no_video:
        write_animation(out / "play.mp4", frames, bg, H, template, P, tview, labels, res, fps)
    print(f"outputs in {out}/")


def write_animation(path, frames, bg, H, template, P, tview, labels, res, fps, width=1280):
    """Side by side: camera with floor trails | live board with growing heatmap."""
    S, size = court_to_canvas(template, 30)
    board0, _, lines = an.dark_board(template, 30)
    att_idx = [i for i, t in enumerate(tview) if t == 0]
    vw = None
    for k, fr in enumerate(frames):
        fg = foreground_mask(fr, bg)
        cam = an.floor_trails(fr, H, P[max(0, k - int(2 * fps)):k + 1], tview, fg)
        dens = an.density(P[:k + 1, att_idx].reshape(-1, 2), S, size)
        col, al = an.colorize(dens)
        board = an._put_lines(an.blend(board0, col, al * min(1.0, (k + 1) / (2 * fps))), lines)
        board = an.trails_board(template, P[max(0, k - int(2 * fps)):k + 1], tview, labels,
                                holder=res.holder[k] if res.holder[k] >= 0 else None, base=board)
        an._caption(board, f"t = {k / fps:4.1f} s   attack heatmap so far + 2 s trails")
        cam = fit_w(cam, width // 2)
        board = fit_w(board, width // 2)
        h = max(cam.shape[0], board.shape[0])
        pad = lambda m: cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(22, 24, 28))
        f = np.hstack([pad(cam), pad(board)])
        if vw is None:
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
        vw.write(f)
    if vw is not None:
        vw.release()


if __name__ == "__main__":
    main()
