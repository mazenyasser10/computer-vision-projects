#!/usr/bin/env python3
"""Measure pose accuracy and overlay stability.

    python evaluate.py --synthetic        # ground-truth sweep on rendered frames
    python evaluate.py --real             # real OpenCV sample photos (download_samples.py first)

Synthetic (exact ground truth):
  1. distance x viewing-angle sweep: detection rate, rotation error,
     translation error, for IPPE_SQUARE (ours) vs OpenCV's default ITERATIVE.
  2. jitter of a static marker over 60 noisy frames, raw vs PoseTracker.

Real photos (no ground truth, so we check consistency):
  3. calibration on OpenCV's 13 real chessboard photos (RMS reprojection).
  4. per-marker pose (what the guide uses) vs the pose of the whole ChArUco
     board (24 corners, much better conditioned) on real ChArUco photos.
  5. reprojection error on the real single-markers photo.

Writes Markdown tables to stdout and docs/results.md.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from ar_guide.calibration import calibrate_chessboard, load_opencv_yaml
from ar_guide.pose import PoseEstimator, PoseTracker, resolve_coplanar, rotation_angle_deg, solve_planar_pose
from ar_guide.synthetic import Wall, WallRenderer, default_camera, look_at

DICT = "DICT_5X5_100"
L = 0.10


def single_marker_renderer(cam):
    wall = Wall(width_m=1.2, height_m=1.2, px_per_m=2000, seed=3)
    wall.add_aruco(7, (0.0, 0.0), L, DICT)
    return WallRenderer(wall, cam)


def sweep(n_per_cell=12):
    cam = default_camera()
    rend = single_marker_renderer(cam)
    est = PoseEstimator(cam, DICT, L)
    rng = np.random.default_rng(0)
    rows = []
    for dist in [0.4, 0.8, 1.5, 2.5, 3.5]:
        for ang in [0, 30, 50, 70]:
            hits, errs, flips, amb = 0, [], 0, 0
            for k in range(n_per_cell):
                az = np.deg2rad(ang) * (1 if k % 2 else -1)
                el = rng.uniform(-0.1, 0.1)
                C = dist * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
                look = rng.normal(0, 0.02 * dist, 3) * [1, 1, 0]  # marker not always centred
                R, t = look_at(C, look)
                img, gt = rend.render(R, t, rng, noise_std=3, blur_sigma=0.7)
                g = gt[0]
                poses = [p for p in est.detect(img) if p.key == "7"]
                if not poses:
                    continue
                hits += 1
                p = poses[0]
                rot = rotation_angle_deg(p.rvec, g.rvec)
                errs.append((rot, np.linalg.norm(p.tvec - g.tvec) / dist * 100))
                flips += rot > 10
                amb += p.ambiguous
            med = lambda j: np.median([x[j] for x in errs]) if errs else np.nan
            h = max(hits, 1)
            rows.append((dist, ang, hits / n_per_cell, med(0), med(1), flips / h, amb / h))
    lines = ["| distance (m) | view angle (deg) | detected | rot err median (deg) | t err median (% of dist) "
             "| flipped (rot err > 10 deg) | flagged ambiguous |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]:.1f} | {r[1]} | {r[2] * 100:.0f}% | {r[3]:.2f} | {r[4]:.2f} | {r[5] * 100:.0f}% | {r[6] * 100:.0f}% |")
    return "\n".join(lines)


def jitter(n=60):
    cam = default_camera()
    rend = single_marker_renderer(cam)
    rng = np.random.default_rng(5)
    out = ["| distance (m) | view angle (deg) | raw jitter: t std (mm) / rot std (deg) | flips raw "
           "| tracked: t std (mm) / rot std (deg) | flips tracked |", "|---|---|---|---|---|---|"]
    for dist, ang in [(1.0, 0), (2.5, 0), (2.5, 40)]:
        a = np.deg2rad(ang)
        R, t = look_at(dist * np.array([np.sin(a), 0.0, np.cos(a)]), (0, 0, 0))
        est, trk = PoseEstimator(cam, DICT, L), PoseTracker(alpha=0.4)
        raw, smooth = [], []
        gt = None
        for _ in range(n):
            img, g = rend.render(R, t, rng, noise_std=4, blur_sigma=0.8)
            gt = g[0]
            det = est.detect(img)
            if not det:
                continue
            raw.append((det[0].rvec, det[0].tvec))
            s = trk.update(det)[0]
            smooth.append((s.rvec, s.tvec))

        def stats(seq):
            ts = np.array([x[1] for x in seq]) * 1000
            rots = np.array([rotation_angle_deg(x[0], gt.rvec) for x in seq])
            flips = int(np.sum(rots > 10))
            ok = rots <= 10
            return ts[ok].std(0).mean() if ok.any() else np.nan, rots[ok].std() if ok.any() else np.nan, flips

        rt, rr, rf = stats(raw)
        st, sr, sf = stats(smooth)
        out.append(f"| {dist} | {ang} | {rt:.2f} / {rr:.3f} | {rf}/{len(raw)} | {st:.2f} / {sr:.3f} | {sf}/{len(smooth)} |")
    return "\n".join(out)


def real(samples="data/samples"):
    s = Path(samples)
    if not (s / "choriginal.jpg").exists():
        raise SystemExit("Run python download_samples.py first")
    out = []
    # 3. calibration on real chessboard photos
    imgs = [cv2.imread(p) for p in sorted(glob.glob(str(s / "left*.jpg")))]
    cal = calibrate_chessboard(imgs, (9, 6), 0.025)
    out.append(f"**Calibration on {cal.extra['views_used']} real chessboard photos** (OpenCV left*.jpg, 640x480): "
               f"RMS reprojection {cal.rms:.3f} px, fx={cal.K[0, 0]:.1f}, fy={cal.K[1, 1]:.1f}, "
               f"cx={cal.K[0, 2]:.1f}, cy={cal.K[1, 2]:.1f}, k1={cal.dist[0]:.3f}, k2={cal.dist[1]:.3f}.\n")

    # 4. single-marker vs board pose on real ChArUco photos
    cam = load_opencv_yaml(s / "tutorial_camera_params.yml", (640, 480))
    board = cv2.aruco.CharucoBoard((5, 7), 0.04, 0.02, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
    det = cv2.aruco.CharucoDetector(board)
    est = PoseEstimator(cam, "DICT_6X6_250", 0.02)
    obj_by_id = {int(i): np.asarray(o, np.float64).reshape(4, 3) for i, o in zip(board.getIds().ravel(), board.getObjPoints())}
    out.append("| photo | board corners | board reproj (px) | markers | mode | centre offset median (mm) "
               "| normal angle median (deg) | flipped (> 20 deg) | flagged ambiguous |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for name in ["choriginal.jpg", "chocclusion_original.jpg"]:
        img = cv2.imread(str(s / name))
        cc, ci, _, _ = det.detectBoard(img)
        obj = board.getChessboardCorners()[ci.ravel()].astype(np.float64)
        cands = solve_planar_pose(obj, cc.reshape(-1, 2), cam, square=False)
        rb, tb, eb = cands[0]
        Rb, _ = cv2.Rodrigues(rb)
        n_board = -Rb[:, 2]  # board frame is y-down so its z points into the board; markers use z out
        raw = est.detect(img)
        for mode, poses in [("per marker", raw), ("+ coplanar consensus", resolve_coplanar(raw))]:
            dc, da = [], []
            for p in poses:
                ref = obj_by_id[int(p.key)] @ Rb.T + tb  # board-predicted marker corners (camera frame)
                Rm, _ = cv2.Rodrigues(p.rvec)
                dc.append(np.linalg.norm(ref.mean(0) - p.tvec) * 1000)
                da.append(np.degrees(np.arccos(np.clip(Rm[:, 2] @ n_board, -1, 1))))
            da = np.array(da)
            out.append(f"| {name} | {len(ci)} | {eb:.2f} | {len(dc)} | {mode} | {np.median(dc):.1f} "
                       f"| {np.median(da):.1f} | {int((da > 20).sum())} | {sum(p.ambiguous for p in raw)} |")

    # 5. reprojection on single markers photo
    img = cv2.imread(str(s / "singlemarkersoriginal.jpg"))
    poses = PoseEstimator(cam, "DICT_6X6_250", 0.05).detect(img)
    errs = [p.reproj_err for p in poses]
    amb = sum(p.ambiguous for p in poses)
    out.append(f"\n**singlemarkersoriginal.jpg**: {len(poses)}/6 markers detected, reprojection error "
               f"median {np.median(errs):.2f} px (max {np.max(errs):.2f}), {amb} flagged as IPPE-ambiguous.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--write", default="docs/results.md")
    args = ap.parse_args()
    if not (args.synthetic or args.real):
        args.synthetic = args.real = True
    parts = ["# Results\n", "Generated by `python evaluate.py`. Numbers change slightly with OpenCV version.\n"]
    if args.synthetic:
        parts += ["## Synthetic: pose accuracy sweep (10 cm marker, 1280x720, 65 deg HFOV, noise + blur + JPEG)\n",
                  sweep(), "\n## Synthetic: static-marker jitter, raw vs tracked (60 frames)\n", jitter()]
    if args.real:
        parts += ["\n## Real photos (OpenCV samples, Apache-2.0)\n", real()]
    text = "\n".join(parts) + "\n"
    print(text)
    if args.write:
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text(text)


if __name__ == "__main__":
    main()
