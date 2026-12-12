#!/usr/bin/env python3
"""Click the 4 true corners of each photo to build labels.json for evaluate.py.

  python label_corners.py data/real            # expects data/real/images/*.jpg
  python label_corners.py data/real --kind id  # tag the labels as ID cards

Keys: left-click = add corner, r = redo, enter = save & next, s = skip, q = quit.
Already-labelled images are skipped, so you can stop and resume. The detector's
guess is drawn in yellow as a hint; click the real corners even if it is right.
Needs opencv-python (the GUI build), not opencv-python-headless.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from docscan import detect_corners, order_corners

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder")
ap.add_argument("--kind", default="page", help="tag stored with each label (page / id / ...)")
a = ap.parse_args()

root = Path(a.folder)
lab_path = root / "labels.json"
labels = json.loads(lab_path.read_text()) if lab_path.exists() else {}
files = sorted(p for p in (root / "images").iterdir()
               if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.name not in labels)
print(f"{len(files)} images to label")

win = "label corners"
cv2.namedWindow(win)
for f in files:
    img = cv2.imread(str(f))
    s = min(1.0, 1100 / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=s, fy=s)
    guess = detect_corners(img)
    pts = []
    cv2.setMouseCallback(win, lambda e, x, y, *_: pts.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    while True:
        d = view.copy()
        if guess.ok:
            cv2.polylines(d, [(guess.corners * s).astype(np.int32)], True, (0, 255, 255), 1)
        for p in pts:
            cv2.circle(d, p, 5, (0, 0, 255), -1)
        cv2.putText(d, f"{f.name}  {len(pts)}/4", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(win, d)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (10, 13) and len(pts) == 4:
            c = order_corners(np.array(pts, np.float32) / s)
            labels[f.name] = {"kind": a.kind, "corners": c.round(1).tolist()}
            lab_path.write_text(json.dumps(labels, indent=1))
            break
        elif k == ord("s"):
            break
        elif k == ord("q"):
            raise SystemExit(f"saved {len(labels)} labels to {lab_path}")
print(f"saved {len(labels)} labels to {lab_path}")
