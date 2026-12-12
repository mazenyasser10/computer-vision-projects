#!/usr/bin/env python3
"""One-time camera calibration.

    # your phone: film the printed ChArUco board (markers/charuco_board.pdf)
    python calibrate.py --video calib.mp4 --out camera.json
    python calibrate.py --images "calib/*.jpg" --out camera.json

    # real sample photos from OpenCV (run download_samples.py first)
    python calibrate.py --board chessboard --images "data/samples/left*.jpg" --out data/opencv_left_camera.json

    # self-test on rendered ChArUco views with known intrinsics
    python calibrate.py --synthetic
"""
import argparse
import glob

import cv2
import numpy as np

from ar_guide.calibration import DEFAULT_BOARD, calibrate_charuco, calibrate_chessboard, make_charuco_board


def video_frames(path, every):
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield f
        i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="glob of calibration photos")
    src.add_argument("--video", help="video of the board; every Nth frame is used")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--every", type=int, default=15, help="frame step for --video")
    ap.add_argument("--board", choices=["charuco", "chessboard"], default="charuco")
    ap.add_argument("--pattern", type=int, nargs=2, default=[9, 6], help="chessboard inner corners")
    ap.add_argument("--square-mm", type=float, help="measured square size (default 35 ChArUco / 25 chessboard)")
    ap.add_argument("--out", default="camera.json")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        from ar_guide.synthetic import charuco_views, default_camera
        truth = default_camera(1280, 720, 65)
        board = make_charuco_board(**DEFAULT_BOARD)
        cam = calibrate_charuco(charuco_views(board, truth, 25), board, verbose=args.verbose)
        print("true K:\n", np.round(truth.K, 1), "\nestimated K:\n", np.round(cam.K, 1))
        print(f"focal error {100 * abs(cam.K[0, 0] / truth.K[0, 0] - 1):.2f} %   RMS {cam.rms:.3f} px")
        return

    frames = (cv2.imread(p) for p in sorted(glob.glob(args.images))) if args.images \
        else video_frames(args.video, args.every)
    if args.board == "chessboard":
        sq = (args.square_mm or 25) / 1000
        cam = calibrate_chessboard(frames, tuple(args.pattern), sq, args.verbose)
    else:
        kw = dict(DEFAULT_BOARD)
        if args.square_mm:
            ratio = kw["marker_m"] / kw["square_m"]
            kw.update(square_m=args.square_mm / 1000, marker_m=args.square_mm / 1000 * ratio)
        cam = calibrate_charuco(frames, make_charuco_board(**kw), verbose=args.verbose)
    cam.save(args.out)
    print(f"RMS reprojection error {cam.rms:.3f} px from {cam.extra['views_used']} views -> {args.out}")
    print("fx, fy, cx, cy =", np.round([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]], 1))
    if cam.rms > 1.0:
        print("RMS > 1 px: remove blurry views or re-measure the board squares.")


if __name__ == "__main__":
    main()
