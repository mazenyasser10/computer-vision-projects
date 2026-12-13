#!/usr/bin/env python3
"""Scan one photo or a folder of photos into rectified, enhanced pages (+ optional PDF).

Examples
  python scan.py photo.jpg                                 # -> outputs/photo_scan.png
  python scan.py photos/ --pdf notes.pdf --lang eng+ara    # batch -> searchable PDF
  python scan.py card.jpg --aspect id --mode color         # ID card, keep colours
  python scan.py photo.jpg --corners "112,80 900,95 940,1210 70,1180"   # skip detection
  python scan.py photo.jpg --manual                        # click the 4 corners yourself
  python scan.py photo.jpg --debug                         # save every pipeline stage
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from docscan import detect_corners, enhance, rectify
from docscan.enhance import MODES
from docscan.pdf_export import write_pdf

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_corners(text: str) -> np.ndarray:
    pts = [tuple(map(float, p.split(","))) for p in text.replace(";", " ").split()]
    if len(pts) != 4:
        raise argparse.ArgumentTypeError("--corners needs 4 points: 'x,y x,y x,y x,y'")
    return np.array(pts, np.float32)


def click_corners(image: np.ndarray) -> np.ndarray | None:
    """Fallback: let the user click 4 corners (needs a GUI build of OpenCV)."""
    pts: list[tuple[int, int]] = []
    scale = min(1.0, 1000 / max(image.shape[:2]))
    view = cv2.resize(image, None, fx=scale, fy=scale)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    win = "click 4 corners (any order), r = reset, enter = done, esc = skip"
    try:
        cv2.namedWindow(win)
    except cv2.error:
        print("  manual mode needs opencv-python (not -headless); use --corners instead", file=sys.stderr)
        return None
    cv2.setMouseCallback(win, on_mouse)
    while True:
        disp = view.copy()
        for p in pts:
            cv2.circle(disp, p, 6, (0, 0, 255), -1)
        if len(pts) > 1:
            cv2.polylines(disp, [np.array(pts)], len(pts) == 4, (0, 255, 0), 2)
        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k == 27:
            pts.clear()
            break
    cv2.destroyWindow(win)
    return np.array(pts, np.float32) / scale if len(pts) == 4 else None


def draw_quad(image, corners, color=(0, 255, 0)):
    out = image.copy()
    t = max(2, max(image.shape[:2]) // 300)
    cv2.polylines(out, [corners.astype(np.int32)], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners.astype(int)):
        cv2.circle(out, (x, y), 3 * t, (0, 0, 255), -1)
        cv2.putText(out, "TL TR BR BL".split()[i], (x + 4 * t, y - 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 0, 255), t)
    return out


def scan_image(image, args):
    """Returns (page, info dict). page is None if no corners were found."""
    if args.corners is not None:
        corners, method = args.corners, "given"
        det = None
    else:
        det = detect_corners(image, args.method)
        corners, method = det.corners, det.method
        if corners is None and args.manual:
            corners, method = click_corners(image), "manual"
    if corners is None:
        if not args.fallback_full:
            return None, {"method": method, "debug": det.debug if det else {}}
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        method = "full-frame"
    warped, H = rectify(image, corners, aspect=args.aspect)
    page = enhance(warped, args.mode)
    return page, {"method": method, "corners": corners, "warped": warped,
                  "debug": det.debug if det else {}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("-o", "--out", default="outputs", help="output folder (default: outputs/)")
    ap.add_argument("--method", choices=["auto", "contour", "hough"], default="auto",
                    help="corner detector (auto = contour, then Hough-line fallback)")
    ap.add_argument("--mode", choices=MODES, default="bw", help="enhancement (default: bw)")
    ap.add_argument("--aspect", default="auto",
                    help="output shape: auto (estimate from perspective, default) | measured | "
                         "a4 | letter | id | <long/short ratio>")
    ap.add_argument("--corners", type=parse_corners, default=None,
                    help="skip detection: 'x,y x,y x,y x,y' in any order")
    ap.add_argument("--manual", action="store_true", help="click corners when detection fails")
    ap.add_argument("--fallback-full", action="store_true",
                    help="if no page is found, enhance the full frame instead of skipping")
    ap.add_argument("--pdf", default=None, help="also write all pages to this PDF")
    ap.add_argument("--lang", default="eng", help="OCR language(s) for the PDF, e.g. eng+ara")
    ap.add_argument("--no-ocr", action="store_true", help="PDF without a text layer")
    ap.add_argument("--debug", action="store_true", help="save edges / detected quad / warp")
    args = ap.parse_args(argv)
    if args.aspect and args.aspect.replace(".", "", 1).isdigit():
        args.aspect = float(args.aspect)

    src = Path(args.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    if not files:
        sys.exit(f"no images found in {src}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pages, failed = [], []
    for f in files:
        image = cv2.imread(str(f))
        if image is None:
            print(f"[skip] {f.name}: cannot read")
            failed.append(f.name)
            continue
        page, info = scan_image(image, args)
        if args.debug:
            dbg = out / "debug"
            dbg.mkdir(exist_ok=True)
            if "edges" in info["debug"]:
                cv2.imwrite(str(dbg / f"{f.stem}_1_edges.png"), info["debug"]["edges"])
            if info.get("corners") is not None:
                cv2.imwrite(str(dbg / f"{f.stem}_2_quad.jpg"), draw_quad(image, info["corners"]))
                cv2.imwrite(str(dbg / f"{f.stem}_3_warped.jpg"), info["warped"])
        if page is None:
            print(f"[fail] {f.name}: no document found (try --method hough, --manual or --corners)")
            failed.append(f.name)
            continue
        dest = out / f"{f.stem}_scan.png"
        cv2.imwrite(str(dest), page)
        pages.append(page)
        print(f"[ok]   {f.name} -> {dest.name}  ({info['method']}, {page.shape[1]}x{page.shape[0]})")

    if args.pdf and pages:
        searchable = write_pdf(pages, args.pdf, lang=args.lang, searchable=not args.no_ocr)
        print(f"PDF: {args.pdf} ({len(pages)} pages, {'searchable' if searchable else 'image-only: install Tesseract for OCR'})")
    print(f"done: {len(pages)} scanned, {len(failed)} failed")
    return 0 if pages else 1


if __name__ == "__main__":
    sys.exit(main())
