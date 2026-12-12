"""Command-line entry point: ``python -m parking_counter <command> ...``

Commands
  synth        generate the synthetic day-long clip + bays + ground truth
  define-bays  click bay polygons on a frame (needs a desktop OpenCV build)
  calibrate    lens calibration from chessboard photos
  run          process a video / camera / image folder
  plot         occupancy-rate chart from a run's occupancy_log.csv
  evaluate     compare a run's per_frame.csv with ground truth
  fit          learn edge / foreground thresholds from labelled frames
  pklot        turn a PKLot lot folder into bays.json + ground_truth.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def _cmd_synth(a):
    from .synthetic import SyntheticConfig, generate

    cfg = SyntheticConfig(hours=a.hours, seconds_per_frame=a.seconds_per_frame, seed=a.seed)
    meta = generate(a.out, cfg)
    print(json.dumps(meta, indent=2))


def _cmd_define(a):
    from .define_bays import define_bays

    define_bays(a.source, a.out, a.bays_per_row)


def _cmd_calibrate(a):
    from .calibration import calibrate_from_chessboard, save_calibration

    paths = sorted(glob.glob(a.images))
    calib = calibrate_from_chessboard(paths, tuple(a.pattern), a.square_size)
    save_calibration(a.out, calib)
    print(f"RMS reprojection error {calib['rms_reprojection_error']:.3f} px from {len(calib['images_used'])} images -> {a.out}")


def _detector_cfg(a):
    from .detector import DetectorConfig

    cfg = DetectorConfig(method=a.method, roi_shrink=a.roi_shrink)
    if a.edge_threshold is not None:
        cfg.edge_threshold = a.edge_threshold
    if getattr(a, "thresholds", None):
        t = json.loads(Path(a.thresholds).read_text())
        cfg.edge_threshold = t.get("edge_threshold", cfg.edge_threshold)
        cfg.fg_threshold = t.get("fg_threshold", cfg.fg_threshold)
        cfg.refdiff_threshold = t.get("refdiff_threshold", cfg.refdiff_threshold)
    if a.fg_threshold is not None:
        cfg.fg_threshold = a.fg_threshold
    if a.refdiff_threshold is not None:
        cfg.refdiff_threshold = a.refdiff_threshold
    return cfg


def _cmd_run(a):
    from .pipeline import RunOptions, run

    res = run(
        RunOptions(
            source=a.source,
            bays_path=a.bays,
            out_dir=a.out,
            detector=_detector_cfg(a),
            calibration=a.calibration,
            empty_reference=a.empty_reference,
            start_time=datetime.fromisoformat(a.start_time) if a.start_time else None,
            seconds_per_frame=a.seconds_per_frame,
            every=a.every,
            max_frames=a.max_frames,
            log_interval_s=a.log_interval,
            smooth_alpha=a.smooth_alpha,
            smooth_min_hold=a.min_hold,
            save_video=not a.no_video,
            show=a.show,
        )
    )
    print(json.dumps(res, indent=2))
    if a.plot:
        from .occupancy_log import plot_occupancy

        print("chart:", plot_occupancy(Path(a.out) / "occupancy_log.csv", Path(a.out) / "occupancy_chart.png"))


def _cmd_plot(a):
    from .occupancy_log import plot_occupancy

    print(plot_occupancy(a.log, a.out, a.title))


def _cmd_eval(a):
    from .evaluation import evaluate

    r = evaluate(a.pred, a.gt)
    per_bay = r.pop("per_bay_accuracy")
    print(json.dumps(r, indent=2))
    worst = sorted(per_bay.items(), key=lambda kv: kv[1])[:5]
    print("worst bays:", ", ".join(f"{b} {v:.3f}" for b, v in worst))


def _cmd_fit(a):
    """Collect raw per-bay cues on labelled frames and choose a threshold for each cue."""
    import cv2

    from .bays import load_bays, scale_bays
    from .detector import DetectorConfig, OccupancyDetector, fit_hybrid_weight, fit_threshold
    from .sources import iter_frames

    bays, size = load_bays(a.bays)
    gt_rows = list(csv.reader(open(a.gt)))
    ids = gt_rows[0][2:]
    gt = {int(r[0]): np.array([int(v) for v in r[2:]]) for r in gt_rows[1:]}
    col = [ids.index(b.id) for b in bays]
    det = None
    cues = {"edges": [], "mog2": [], "refdiff": []}
    L = []
    for idx, _, frame in iter_frames(a.source, every=a.every):
        if det is None:
            h, w = frame.shape[:2]
            if size and tuple(size) != (w, h):
                bays = scale_bays(bays, tuple(size), (w, h))
            det = OccupancyDetector(bays, frame.shape, DetectorConfig(method="mog2", roi_shrink=a.roi_shrink))
            if a.empty_reference:
                det.set_reference(cv2.resize(cv2.imread(a.empty_reference), (w, h)))
        lab = gt.get(idx)
        # oracle gating while fitting: MOG2 learns only bays that are truly empty
        det.process(frame, gate=None if lab is None else lab[col] > 0)
        if det.has_reference:
            det.refdiff_scores(det._gray(det._normalise(frame)))
        if lab is None or det._frames_seen <= det.cfg.warmup_frames:
            continue
        for k in cues:
            cues[k].append(det.last_raw[k].copy())
        L.append(lab[col])
    L = np.array(L)
    valid = L >= 0
    y = L[valid] > 0
    out = {"samples": int(valid.sum())}
    names = ["edges", "mog2"] + (["refdiff"] if det.has_reference else [])
    key = {"edges": "edge_threshold", "mog2": "fg_threshold", "refdiff": "refdiff_threshold"}
    X = {}
    for k in names:
        X[k] = np.array(cues[k])[valid]
        t, ba = fit_threshold(X[k], y)
        out[key[k]] = round(t, 4)
        out[f"{k}_balanced_acc"] = round(ba, 4)
    second = "refdiff" if det.has_reference else "mog2"
    ba, acc = fit_hybrid_weight(X["edges"], X[second], y, out["edge_threshold"], out[key[second]])
    out[f"hybrid(edges+{second})_balanced_acc"] = round(ba, 4)
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))


def _cmd_pklot(a):
    from .pklot import prepare_pklot_folder

    print(json.dumps(prepare_pklot_folder(a.folder, a.out), indent=2))


def _add_detector_args(p):
    p.add_argument("--method", choices=["edges", "mog2", "refdiff", "hybrid"], default="hybrid")
    p.add_argument("--edge-threshold", type=float)
    p.add_argument("--fg-threshold", type=float)
    p.add_argument("--refdiff-threshold", type=float)
    p.add_argument("--thresholds", help="JSON written by `fit --out`")
    p.add_argument("--roi-shrink", type=float, default=0.15)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m parking_counter", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synth", help="generate synthetic clip")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--hours", type=float, default=14.0)
    p.add_argument("--seconds-per-frame", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(fn=_cmd_synth)

    p = sub.add_parser("define-bays", help="interactive bay drawing")
    p.add_argument("source", help="image, video or camera index (first frame is used)")
    p.add_argument("--out", default="data/bays.json")
    p.add_argument("--bays-per-row", type=int, default=8)
    p.set_defaults(fn=_cmd_define)

    p = sub.add_parser("calibrate", help="chessboard lens calibration")
    p.add_argument("images", help='glob, e.g. "data/chessboard/*.jpg"')
    p.add_argument("--pattern", type=int, nargs=2, default=[9, 6], metavar=("COLS", "ROWS"))
    p.add_argument("--square-size", type=float, default=1.0)
    p.add_argument("--out", default="data/camera.json")
    p.set_defaults(fn=_cmd_calibrate)

    p = sub.add_parser("run", help="run the occupancy counter")
    p.add_argument("source", help="video file, camera index, or folder of images")
    p.add_argument("--bays", required=True)
    p.add_argument("--out", default="outputs/run")
    _add_detector_args(p)
    p.add_argument("--calibration", help="camera.json from `calibrate`")
    p.add_argument("--empty-reference", help="photo of the empty lot (enables refdiff, masks static edges, warms MOG2)")
    p.add_argument("--start-time", help="ISO time of the first frame, e.g. 2026-12-12T07:00:00")
    p.add_argument("--seconds-per-frame", type=float, help="override 1/fps (time-lapse footage)")
    p.add_argument("--every", type=int, default=1, help="process every Nth frame")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--log-interval", type=float, default=60.0, help="seconds between occupancy-log rows")
    p.add_argument("--smooth-alpha", type=float, default=0.15)
    p.add_argument("--min-hold", type=int, default=5)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--show", action="store_true", help="live window (desktop OpenCV only)")
    p.add_argument("--plot", action="store_true", help="also write occupancy_chart.png")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("plot", help="occupancy chart from a log")
    p.add_argument("log")
    p.add_argument("--out", default="outputs/occupancy_chart.png")
    p.add_argument("--title", default="Parking occupancy")
    p.set_defaults(fn=_cmd_plot)

    p = sub.add_parser("evaluate", help="score a run against ground truth")
    p.add_argument("pred", help="per_frame.csv from a run")
    p.add_argument("gt", help="ground_truth.csv")
    p.set_defaults(fn=_cmd_eval)

    p = sub.add_parser("fit", help="fit thresholds from labelled frames")
    p.add_argument("source")
    p.add_argument("--bays", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--roi-shrink", type=float, default=0.15)
    p.add_argument("--empty-reference", help="photo of the empty lot (enables refdiff, masks static edges)")
    p.add_argument("--out", help="write thresholds JSON here")
    p.set_defaults(fn=_cmd_fit)

    p = sub.add_parser("pklot", help="prepare a PKLot lot folder")
    p.add_argument("folder")
    p.add_argument("--out", default="data/pklot")
    p.set_defaults(fn=_cmd_pklot)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
