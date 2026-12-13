"""Command-line interface.

    python -m produce_sizer marker      --mm 50 -o marker.png
    python -m produce_sizer calibrate   "calib/*.jpg" --pattern 9x6 --square-mm 25 -o camera.json
    python -m produce_sizer measure     photos/ --camera camera.json --marker-mm 50 --profile tomato -o outputs/
    python -m produce_sizer synth       -o data/synthetic
    python -m produce_sizer evaluate    data/synthetic
    python -m produce_sizer train-grader outputs/measurements.csv -o grader.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import grading
from .calibration import CameraModel, calibrate_from_glob
from .pipeline import SizerConfig, measure_photo
from .reference import click_corners, make_marker_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _pattern(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x")
    return int(a), int(b)


def cmd_marker(a) -> int:
    side_px = int(round(a.mm / 25.4 * a.dpi))
    img = make_marker_image(a.id, side_px, border_px=side_px // 8)
    cv2.imwrite(a.out, img)
    # embed DPI hint is not supported by cv2; tell the user the physical size instead
    print(f"Wrote {a.out}: black square = {a.mm} mm at {a.dpi} dpi ({side_px} px). "
          "Print at 100 % scale (no 'fit to page') and measure the black square with a ruler; "
          "pass that measured value as --marker-mm.")
    return 0


def cmd_calibrate(a) -> int:
    cam = calibrate_from_glob(a.images, pattern=_pattern(a.pattern), square_mm=a.square_mm)
    cam.save(a.out)
    print(f"RMS reprojection error: {cam.rms:.3f} px (good: < 0.5 px)")
    print("K =\n", np.array2string(cam.K, precision=2))
    print("dist =", np.array2string(cam.dist.ravel(), precision=4))
    print(f"Saved {a.out}")
    return 0


def _config_from_args(a) -> SizerConfig:
    cfg = SizerConfig(
        marker_mm=a.marker_mm, marker_id=a.marker_id, px_per_mm=a.px_per_mm,
        channel=a.channel, min_area_mm2=a.min_area_mm2, split_touching=a.split,
        min_item_mm=a.min_item_mm, grabcut=a.grabcut, height_model=a.height_model,
        white_balance=not a.no_wb, profile=a.profile,
    )
    if a.ref_size:
        w, h = (float(v) for v in a.ref_size.lower().split("x"))
        cfg.ref_size_mm = (w, h)
    elif a.card:
        cfg.ref_size_mm = (85.60, 53.98)
    if a.ref_corners:
        v = [float(x) for x in a.ref_corners.split(",")]
        cfg.ref_corners = np.array(v, np.float64).reshape(4, 2)
    if a.scale_line:
        v = [float(x) for x in a.scale_line.split(",")]
        if len(v) != 5:
            raise SystemExit("--scale-line needs x1,y1,x2,y2,mm")
        cfg.scale_line = tuple(v)
    if a.grader:
        cfg.grader = grading.load_model(a.grader)
    return cfg


def cmd_measure(a) -> int:
    src = Path(a.input)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    if not paths:
        print(f"No images in {src}", file=sys.stderr)
        return 1
    cam = CameraModel.load(a.camera) if a.camera else None
    cfg = _config_from_args(a)
    if (a.click or a.card or a.ref_size) and cfg.ref_size_mm is None:
        print("--click needs --card or --ref-size WxH", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"skip unreadable {p}")
            continue
        if a.click:
            cfg.ref_corners = click_corners(img)
        try:
            res = measure_photo(img, cam, cfg)
        except RuntimeError as e:
            print(f"{p.name}: {e}")
            continue
        cv2.imwrite(str(out / f"{p.stem}_annotated.jpg"), res.annotated)
        cv2.imwrite(str(out / f"{p.stem}_topdown.jpg"), res.annotated_rectified)
        (out / f"{p.stem}.json").write_text(json.dumps({"image": p.name, "info": res.info,
                                                         "items": res.items}, indent=2, default=float))
        for it in res.items:
            rows.append({"image": p.name, **it, "label": ""})
        ref = res.info["reference"]
        hdr = f"{p.name}: {len(res.items)} item(s)"
        if ref.get("camera_height_mm"):
            hdr += f", camera {ref['camera_height_mm']:.0f} mm above table, tilt {ref['tilt_deg']:.1f} deg"
        print(hdr)
        for w in ("warning", "tilt_warning", "scale_warning"):
            if w in res.info:
                print("  !", res.info[w])
        for it in res.items:
            extra = f" {it.get('size_class', '')} {it.get('ripeness', '')}".rstrip()
            print(f"  #{it['id']}: L {it['length_mm']:.1f} x W {it['width_mm']:.1f} mm, "
                  f"eqD {it['equiv_diameter_mm']:.1f} mm, ~{it['est_volume_cm3']:.0f} cm3{extra}")
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "measurements.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out / 'measurements.csv'} ({len(rows)} rows)")
    return 0


def cmd_synth(a) -> int:
    from .synthetic import make_dataset
    make_dataset(a.out, n_calib=a.n_calib, n_scenes=a.n_scenes, seed=a.seed)
    print(f"Synthetic dataset written to {a.out}")
    return 0


def evaluate(root: str | Path, height_model: str = "round", channel: str = "auto",
             verbose: bool = True) -> dict:
    """Calibrate on root/calib, measure root/scenes, compare with ground truth."""
    root = Path(root)
    gt = json.loads((root / "ground_truth.json").read_text())
    cb = gt["chessboard"]
    cam = calibrate_from_glob(str(root / "calib" / "*.png"), pattern=tuple(cb["inner_corners"]),
                              square_mm=cb["square_mm"], verbose=False)
    cfg = SizerConfig(marker_mm=gt["marker_mm"], height_model=height_model, channel=channel)
    errs, missed, n = [], 0, 0
    for name, sc in gt["scenes"].items():
        res = measure_photo(cv2.imread(str(root / "scenes" / name)), cam, cfg)
        for f in sc["fruits"]:
            n += 1
            if not res.items:
                missed += 1
                continue
            d = min(res.items, key=lambda it: np.hypot(it["centroid_x_mm"] - f["x_mm"], it["centroid_y_mm"] - f["y_mm"]))
            if np.hypot(d["centroid_x_mm"] - f["x_mm"], d["centroid_y_mm"] - f["y_mm"]) > 0.3 * f["width_mm"]:
                missed += 1
                continue
            errs.append((d["length_mm"] - f["length_mm"], d["width_mm"] - f["width_mm"],
                         (d["length_mm"] - f["length_mm"]) / f["length_mm"] * 100,
                         (d["width_mm"] - f["width_mm"]) / f["width_mm"] * 100))
    e = np.array(errs) if errs else np.zeros((0, 4))
    report = {
        "calibration_rms_px": cam.rms,
        "focal_error_pct": float(abs(cam.K[0, 0] - gt["K"][0][0]) / gt["K"][0][0] * 100),
        "items": n, "detected": n - missed,
        "length_mae_mm": float(np.abs(e[:, 0]).mean()) if len(e) else None,
        "width_mae_mm": float(np.abs(e[:, 1]).mean()) if len(e) else None,
        "length_bias_mm": float(e[:, 0].mean()) if len(e) else None,
        "width_bias_mm": float(e[:, 1].mean()) if len(e) else None,
        "length_mape_pct": float(np.abs(e[:, 2]).mean()) if len(e) else None,
        "width_mape_pct": float(np.abs(e[:, 3]).mean()) if len(e) else None,
    }
    if verbose:
        print(json.dumps(report, indent=2))
    return report


def cmd_evaluate(a) -> int:
    evaluate(a.root, a.height_model, a.channel)
    return 0


def cmd_train(a) -> int:
    model = grading.train_centroids(a.csv, label_col=a.label_col)
    grading.save_model(model, a.out)
    print(f"Trained on {model['n']} items, classes {list(model['centroids'])}, "
          f"leave-one-out accuracy {model['loo_accuracy']:.1%}. Saved {a.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="produce_sizer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("marker", help="write a printable ArUco reference marker")
    p.add_argument("--mm", type=float, default=50.0)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--id", type=int, default=0)
    p.add_argument("-o", "--out", default="marker.png")
    p.set_defaults(fn=cmd_marker)

    p = sub.add_parser("calibrate", help="calibrate the camera from chessboard photos")
    p.add_argument("images", help='glob, e.g. "calib/*.jpg" (quote it)')
    p.add_argument("--pattern", default="9x6", help="inner corners, cols x rows")
    p.add_argument("--square-mm", type=float, default=25.0)
    p.add_argument("-o", "--out", default="camera.json")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("measure", help="measure produce in a photo or a folder of photos")
    p.add_argument("input")
    p.add_argument("--camera", help="camera.json from `calibrate` (strongly recommended)")
    p.add_argument("--marker-mm", type=float, default=50.0, help="measured side of the printed ArUco black square")
    p.add_argument("--marker-id", type=int)
    p.add_argument("--card", action="store_true", help="reference is an ID-1 card (85.60 x 53.98 mm)")
    p.add_argument("--ref-size", help="reference rectangle size WxH in mm, e.g. 210x297 for A4")
    p.add_argument("--ref-corners", help="x1,y1,...,x4,y4 of the reference rectangle in the photo")
    p.add_argument("--scale-line", help="ruler reference x1,y1,x2,y2,mm: two tick marks a known distance apart "
                   "(scale only; straight-down photos)")
    p.add_argument("--click", action="store_true", help="click the 4 reference corners in a window")
    p.add_argument("--profile", choices=sorted(grading.PROFILES), default="generic")
    p.add_argument("--grader", help="learned grader JSON from `train-grader`")
    p.add_argument("--channel", default="auto")
    p.add_argument("--grabcut", action="store_true", help="refine each outline with GrabCut")
    p.add_argument("--split", action="store_true", help="split touching items (watershed)")
    p.add_argument("--min-item-mm", type=float, default=15.0)
    p.add_argument("--min-area-mm2", type=float, default=50.0)
    p.add_argument("--px-per-mm", type=float)
    p.add_argument("--height-model", default="round", help="round | none | fixed:<mm>")
    p.add_argument("--no-wb", action="store_true", help="disable white balance from the marker's white margin")
    p.add_argument("-o", "--out", default="outputs")
    p.set_defaults(fn=cmd_measure)

    p = sub.add_parser("synth", help="render a synthetic calibration + produce dataset")
    p.add_argument("-o", "--out", default="data/synthetic")
    p.add_argument("--n-calib", type=int, default=14)
    p.add_argument("--n-scenes", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("evaluate", help="calibrate + measure a synthetic dataset and report errors")
    p.add_argument("root", nargs="?", default="data/synthetic")
    p.add_argument("--height-model", default="round")
    p.add_argument("--channel", default="auto")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("train-grader", help="fit a colour grader on a labelled measurements.csv")
    p.add_argument("csv")
    p.add_argument("--label-col", default="label")
    p.add_argument("-o", "--out", default="grader.json")
    p.set_defaults(fn=cmd_train)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)
