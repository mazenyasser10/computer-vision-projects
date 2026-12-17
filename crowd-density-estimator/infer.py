"""Estimate crowd density on images and save heat-map overlays with a safety level.

    python infer.py assets/demo_inputs/*.jpg --weights outputs/cnn/light_partA.pt
    python infer.py frame.jpg --weights outputs/classical/classical_gbr_partA.pkl \
        --px-per-m-top 18 --px-per-m-bottom 45 --calibrated

Without --calibrated the pixels-per-metre values are placeholders and the overlay says so.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from crowd.estimators import load_estimator
from crowd.safety import LEVEL_NAMES, SafetyConfig, analyse, render


def config_from_args(args) -> SafetyConfig:
    return SafetyConfig(px_per_m_top=args.px_per_m_top, px_per_m_bottom=args.px_per_m_bottom,
                        caution_ppm2=args.caution, overcrowded_ppm2=args.overcrowded,
                        calibrated=args.calibrated)


def add_safety_args(ap):
    ap.add_argument("--px-per-m-top", type=float, default=25.0, help="ground scale at the top row")
    ap.add_argument("--px-per-m-bottom", type=float, default=50.0, help="ground scale at the bottom row")
    ap.add_argument("--caution", type=float, default=2.0, help="people/m² where CAUTION starts")
    ap.add_argument("--overcrowded", type=float, default=4.0, help="people/m² where OVERCROWDED starts")
    ap.add_argument("--calibrated", action="store_true", help="the px/m values were measured")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", required=True, help=".pt (CNN) or .pkl (classical)")
    ap.add_argument("--out", default="outputs/infer")
    add_safety_args(ap)
    args = ap.parse_args()

    est = load_estimator(args.weights)
    cfg = config_from_args(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summary = []
    for p in args.images:
        img = cv2.imread(p)
        if img is None:
            print(f"skip {p}: not an image"); continue
        rep = analyse(est.density(img), cfg)
        vis = render(img, rep, cfg, title=f"{est.name}: {Path(p).name}")
        dst = out / f"{Path(p).stem}_{est.name}.jpg"
        cv2.imwrite(str(dst), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        row = {"image": p, "method": est.name, "count": round(rep.count, 1), "level": LEVEL_NAMES[rep.overall],
               "peak_ppm2": round(rep.peak_ppm2, 2), "area_frac": {k: round(v, 3) for k, v in rep.frac.items()}}
        summary.append(row); print(json.dumps(row))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
