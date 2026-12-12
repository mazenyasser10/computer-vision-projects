#!/usr/bin/env python3
"""Score automatic calibration on synthetic scenes with known homographies.

Reports, per court and view type, the mean court-plane error (metres, up to
the court's mirror symmetry) and the success rate (error < 0.5 m), plus the
player-projection error for the stretch goal.

  python evaluate.py --n 25
"""
import argparse
import time

import numpy as np

from courtview.calibrate import court_error_m
from courtview.pipeline import calibrate
from courtview.render import apply_h
from courtview.synth import render_scene
from courtview.templates import get_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="scenes per court/view")
    ap.add_argument("--courts", default="basketball,futsal")
    ap.add_argument("--views", default="full,partial")
    args = ap.parse_args()
    print(f"{'court':<11}{'view':<9}{'n':>4}{'success':>9}"
          f"{'median err':>12}{'player err':>12}{'sec/img':>9}")
    for court in args.courts.split(","):
        t = get_template(court)
        for view in args.views.split(","):
            errs, perr, secs = [], [], []
            for seed in range(args.n):
                img, Ht, players = render_scene(t, seed=1000 + seed, view=view)
                t0 = time.time()
                try:
                    v = calibrate(img, t)
                    e = court_error_m(v.H, Ht, t, img.shape)
                except RuntimeError:
                    v, e = None, np.inf
                secs.append(time.time() - t0)
                errs.append(e)
                if v is not None and e < 0.5:
                    # stretch goal: project the true foot pixels, compare in metres
                    feet = np.array([p["foot_px"] for p in players])
                    true = np.array([p["court_xy"] for p in players])
                    est = v.image_to_court(feet)
                    best = min(np.linalg.norm(apply_h(S, est) - true, axis=1).mean()
                               for S in t.symmetries())
                    perr.append(best)
            errs = np.array(errs)
            ok = errs < 0.5
            print(f"{court:<11}{view:<9}{len(errs):>4}{ok.mean():>9.0%}"
                  f"{np.median(errs[ok]) if ok.any() else np.nan:>11.2f}m"
                  f"{np.mean(perr) if perr else np.nan:>11.2f}m{np.mean(secs):>9.1f}")


if __name__ == "__main__":
    main()
