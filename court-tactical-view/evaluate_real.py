#!/usr/bin/env python3
"""Run the pipeline on the real photos from samples/real_images.json.

For every image: automatic calibration (with the listed floor hint), an
overlay of the fitted court, and, where hand-annotated keypoints exist, the
court-plane error of the automatic result against the annotation plus the
manual-mode tactical view with the annotated player positions (stretch goal).

  python download_samples.py      # once
  python evaluate_real.py --out outputs/real
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from courtview.calibrate import court_error_m, homography_from_points
from courtview.pipeline import CourtView, calibrate, render_outputs
from courtview.render import overlay_template
from courtview.templates import get_template


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="outputs/real")
    ap.add_argument("--no-hints", action="store_true",
                    help="ignore the floor_point hints (fully automatic floor detection)")
    args = ap.parse_args()
    here = Path(__file__).parent
    items = json.loads((here / "samples" / "real_images.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'image':<46}{'court':<11}{'fit score':>10}{'auto err vs hand':>18}")
    for it in items:
        path = Path(args.data) / it["file"]
        img = cv2.imread(str(path))
        if img is None:
            print(f"{it['file']:<46}missing, run download_samples.py")
            continue
        t = get_template(it["court"])
        stem = path.stem[:40]
        try:
            hint = None if args.no_hints else it.get("floor_point")
            view = calibrate(img, t, floor_point=hint)
            cv2.imwrite(str(out / f"{stem}_auto.jpg"), overlay_template(img, t, view.H))
            support = view.info.get("support", 0.0)
        except RuntimeError:
            view, support = None, float("nan")
        err = ""
        if "keypoints" in it:
            court = [k["court"] for k in it["keypoints"]]
            px = [k["px"] for k in it["keypoints"]]
            H_hand = homography_from_points(court, px)
            if view is not None:
                e = court_error_m(view.H, H_hand, t, img.shape)
                err = f"{e:.2f} m" if np.isfinite(e) and e < 100 else "failed"
            manual = CourtView(H_hand, {"mode": "manual"}, {})
            pos = it.get("positions_px", {})
            outs, positions = render_outputs(img, t, manual, np.array(list(pos.values())) if pos else None,
                                             list(pos.keys()) or None)
            for k, v in outs.items():
                cv2.imwrite(str(out / f"{stem}_manual_{k}.jpg"), v)
            if positions is not None:
                for name, (x, y) in zip(pos, positions):
                    print(f"    {name}: x={x:5.2f} m, y={y:5.2f} m")
        print(f"{it['file'][:45]:<46}{it['court']:<11}{support:>10.2f}{err:>18}")
    print(f"overlays saved to {out}/  (judge the auto overlays by eye where no annotation exists)")


if __name__ == "__main__":
    main()
