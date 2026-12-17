#!/usr/bin/env python3
"""Score tracking, possession and pass detection on simulated possessions.

Each seed gives a different camera, floor and play. The court is calibrated
automatically on the clip's median background, so calibration errors are
part of the result.
"""
import argparse
import json

import numpy as np

from courtview.calibrate import court_error_m
from courtview.pipeline import calibrate
from courtview.play import render_frames, simulate_play
from courtview.templates import get_template
from courtview.tracking import median_background, track_clip
from track_play import align_to_truth, evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--court", default="basketball")
    a = ap.parse_args()
    t = get_template(a.court)
    rows = []
    for seed in range(a.seeds):
        play = simulate_play(t, seed=seed)
        frames = list(render_frames(play, seed=seed))
        bg = median_background(frames)
        H = calibrate(bg, t).H
        cal = court_error_m(H, play.H, t, bg.shape)
        H = align_to_truth(H, play.H, t)
        res, _ = track_clip(frames, H, 5, play.fps, bg=bg, court_size=(t.length, t.width))
        r = {"seed": seed, "calib_err_m": cal, **evaluate(res, play, res.positions())}
        rows.append(r)
        print(json.dumps(r))
    keys = ["calib_err_m", "position_err_median_m", "position_err_p95_m", "id_correct",
            "holder_agree", "distance_err_median"]
    print("\nmean over seeds:")
    for k in keys:
        print(f"  {k:24s} {np.mean([r[k] for r in rows]):.3f}")
    tp = sum(r["passes_correct"] for r in rows)
    print(f"  passes: {tp}/{sum(r['passes_true'] for r in rows)} found (recall), "
          f"{tp}/{sum(r['passes_detected'] for r in rows)} detections correct (precision)")


if __name__ == "__main__":
    main()
