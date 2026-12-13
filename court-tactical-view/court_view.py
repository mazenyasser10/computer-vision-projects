#!/usr/bin/env python3
"""Detect court lines in a photo and produce a top-down tactical view.

Examples
--------
  # automatic calibration
  python court_view.py photo.jpg --court basketball

  # project player / ball positions (stretch goal) given as pixel coords
  python court_view.py photo.jpg --court futsal --points "512,440;730,388" --labels "A,B"

  # click the positions yourself (needs a desktop OpenCV build)
  python court_view.py photo.jpg --court basketball --click

  # manual fallback: give the four court corners
  # order: near-left, near-right, far-right, far-left
  python court_view.py photo.jpg --court basketball --corners "40,610;1240,600;905,300;300,305"
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from courtview.pipeline import calibrate, render_outputs
from courtview.templates import TEMPLATES, get_template


def parse_points(s):
    if not s:
        return None
    return np.array([[float(v) for v in p.split(",")] for p in s.split(";") if p.strip()])


def click_points(img, title, n=None):
    """Collect left-clicks in an OpenCV window. Enter/Space/Esc to finish."""
    pts = []
    disp = img.copy()

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            cv2.circle(disp, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(disp, str(len(pts)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, cb)
    while True:
        cv2.imshow(title, disp)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32, 27) or (n is not None and len(pts) >= n):
            break
    cv2.destroyWindow(title)
    return np.array(pts, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--court", default="basketball", choices=sorted(TEMPLATES))
    ap.add_argument("--out", default="outputs", help="output folder")
    ap.add_argument("--points", help='pixel positions to project, "x,y;x,y;..." (feet / ball contact)')
    ap.add_argument("--labels", help='labels for --points, "A,B,..."')
    ap.add_argument("--click", action="store_true", help="click positions to project in a window")
    ap.add_argument("--corners", help="manual calibration: 4 corner pixels near-left;near-right;far-right;far-left")
    ap.add_argument("--manual", action="store_true", help="click the 4 corners instead of auto detection")
    ap.add_argument("--floor-point", help='"x,y" pixel on the court floor, helps when auto floor detection picks the wrong surface')
    ap.add_argument("--debug", action="store_true", help="also save line/floor masks")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    template = get_template(args.court)

    corners = parse_points(args.corners)
    if args.manual:
        print("Click the court corners: near-left, near-right, far-right, far-left")
        corners = click_points(img, "corners", 4)
    fp = parse_points(args.floor_point)
    view = calibrate(img, template, manual_corners=corners,
                     floor_point=fp[0] if fp is not None else None)

    pts = parse_points(args.points)
    if args.click:
        print("Click player feet / ball, then press Enter")
        pts = click_points(img, "positions")
    labels = args.labels.split(",") if args.labels else (
        [str(i + 1) for i in range(len(pts))] if pts is not None else None)

    outs, positions = render_outputs(img, template, view, pts, labels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    for k, v in outs.items():
        cv2.imwrite(str(out / f"{stem}_{k}.jpg"), v)
    if args.debug and view.debug:
        cv2.imwrite(str(out / f"{stem}_linemask.png"), view.debug["line_mask"])
        cv2.imwrite(str(out / f"{stem}_floor.png"), view.debug["floor"])
    result = {"court": args.court, "H_court_to_image": view.H.tolist(),
              "info": {k: v for k, v in view.info.items() if not isinstance(v, np.ndarray)}}
    if positions is not None:
        result["positions_m"] = [{"label": l, "x": round(float(x), 2), "y": round(float(y), 2)}
                                 for l, (x, y) in zip(labels, positions)]
    (out / f"{stem}_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["info"], indent=2))
    if positions is not None:
        for p in result["positions_m"]:
            print(f"{p['label']}: x={p['x']:.2f} m, y={p['y']:.2f} m")
    print(f"saved outputs to {out}/")


if __name__ == "__main__":
    main()
