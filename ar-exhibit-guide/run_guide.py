#!/usr/bin/env python3
"""Run the AR exhibit guide on a webcam, a video, photos, or synthetic footage.

    python run_guide.py --camera 0 --calib camera.json --show
    python run_guide.py --video campus_walk.mp4 --calib camera.json --out outputs/guide.mp4
    python run_guide.py --images "data/samples/singlemarkersoriginal.jpg" \
        --calib data/samples/tutorial_camera_params.yml --exhibits exhibits_opencv_samples.json \
        --out outputs/real
    python run_guide.py --synthetic --out outputs/synthetic_demo.mp4

Without --calib the intrinsics are guessed from a 65 degree field of view
(overlays still line up, but distances are approximate).
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np

from ar_guide.calibration import CameraModel, load_opencv_yaml
from ar_guide.content import ExhibitCatalog
from ar_guide.overlay import OverlayRenderer
from ar_guide.planar_target import PlanarTargetDetector
from ar_guide.pose import PoseEstimator, PoseTracker, resolve_coplanar


class Guide:
    """Glue: detectors -> tracker -> overlay renderer."""

    def __init__(self, cam: CameraModel, catalog: ExhibitCatalog, track: bool = True, debug: bool = False,
                 coplanar: bool = False):
        self.cam, self.catalog, self.coplanar = cam, catalog, coplanar
        self.aruco = PoseEstimator(cam, catalog.dictionary, catalog.marker_length)
        self.targets = PlanarTargetDetector(cam)
        for t in catalog.image_targets:
            img = cv2.imread(str(catalog.base_dir / t.image))
            if img is None:
                print(f"warning: image target {t.image} not found, skipping")
                continue
            self.targets.add_target(t.name, img, t.width_m)
        self.tracker = PoseTracker(alpha=0.6) if track else None
        self.renderer = OverlayRenderer(cam, debug=debug)

    def process(self, frame: np.ndarray):
        poses = self.aruco.detect(frame)
        if self.coplanar:
            poses = resolve_coplanar(poses)
        poses += self.targets.detect(frame)
        if self.tracker:
            poses = self.tracker.update(poses)
        out = frame.copy()
        # Draw far markers first so the nearest card ends up on top.
        for p in sorted(poses, key=lambda p: -p.distance_m):
            self.renderer.draw(out, p, self.catalog.get(p.key))
        return out, poses


def load_camera(path: str | None, size: tuple[int, int]) -> CameraModel:
    if not path:
        print("warning: no --calib given, guessing intrinsics from a 65 deg FOV")
        return CameraModel.from_fov(*size)
    cam = load_opencv_yaml(path, size) if path.endswith((".yml", ".yaml")) else CameraModel.load(path)
    return cam.scaled_to(*size)


def frame_source(args):
    if args.synthetic:
        from ar_guide.markers import sample_image_target
        from ar_guide.synthetic import WallRenderer, default_camera, demo_wall, walkthrough_poses
        cam = default_camera()
        tgt_path = Path("markers/sample_image_target.png")
        tgt = cv2.imread(str(tgt_path)) if tgt_path.exists() else sample_image_target()
        r = WallRenderer(demo_wall(image_target=tgt), cam)
        rng = np.random.default_rng(1)
        for R, t in walkthrough_poses(args.frames):
            yield r.render(R, t, rng)[0], cam
        return
    if args.images:
        for p in sorted(glob.glob(args.images)):
            img = cv2.imread(p)
            if img is not None:
                yield img, Path(p).stem
        return
    cap = cv2.VideoCapture(args.camera if args.camera is not None else args.video)
    if not cap.isOpened():
        raise SystemExit("could not open video source")
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int)
    src.add_argument("--video")
    src.add_argument("--images", help="glob of photos; each is processed independently")
    src.add_argument("--synthetic", action="store_true", help="render a virtual exhibit wall walkthrough")
    ap.add_argument("--calib", help="camera.json from calibrate.py, or an OpenCV .yml")
    ap.add_argument("--exhibits", default="exhibits.json")
    ap.add_argument("--out", help="output video (.mp4) or, with --images, an output folder")
    ap.add_argument("--frames", type=int, default=240, help="synthetic frame count")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--debug", action="store_true", help="draw axes and pose numbers")
    ap.add_argument("--no-track", action="store_true", help="disable smoothing / flip resolution")
    ap.add_argument("--coplanar", action="store_true",
                    help="markers share one wall/table: fix pose flips by normal consensus")
    args = ap.parse_args()

    catalog = ExhibitCatalog.load(args.exhibits)
    guide, writer, n, t0 = None, None, 0, time.time()
    for frame, tag in frame_source(args):
        h, w = frame.shape[:2]
        if guide is None or args.images:
            cam = tag if isinstance(tag, CameraModel) else load_camera(args.calib, (w, h))
            guide = Guide(cam, catalog, track=not (args.no_track or args.images), debug=args.debug,
                          coplanar=args.coplanar)
        out, poses = guide.process(frame)
        n += 1
        if args.images:
            found = ", ".join(f"{p.key}@{p.distance_m:.2f}m" for p in poses)
            print(f"{tag}: {found or 'no markers'}")
            if args.out:
                Path(args.out).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(args.out) / f"{tag}_ar.jpg"), out)
        elif args.out:
            if writer is None:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(out)
        if args.show:
            cv2.imshow("AR exhibit guide", out)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    if writer:
        writer.release()
    print(f"{n} frames, {n / max(time.time() - t0, 1e-6):.1f} fps")


if __name__ == "__main__":
    main()
