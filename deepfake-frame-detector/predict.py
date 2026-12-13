"""Run the detector on a video or an image.

  python predict.py --ckpt runs/exp/best.pt --input clip.mp4 --frames 32 --save-vis out/clip
  python predict.py --ckpt runs/exp/best.pt --input face.jpg --explain gradcam --save-vis out/face

For a video: detect the largest face in --frames evenly spaced frames, classify each crop,
then decide REAL/FAKE by majority vote over frames (ties broken by mean probability).
--explain adds Grad-CAM or occlusion heat-maps to the saved crops.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dfd.data import build_transforms
from dfd.explain import GradCAM, occlusion_map, overlay
from dfd.faces import FaceDetector, center_crop, crop_face
from dfd.infer import pick_device
from dfd.metrics import aggregate_videos
from dfd.model import gradcam_layer, load_checkpoint
from dfd.video import VIDEO_EXTS, sample_frames


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="video or image file")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--detector", default="yunet", choices=["yunet", "haar", "none"])
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--explain", choices=["gradcam", "occlusion"])
    ap.add_argument("--save-vis", help="folder for annotated crops and result.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, ck = load_checkpoint(args.ckpt, device)
    tf = build_transforms(ck["size"], train=False)
    detector = None if args.detector == "none" else FaceDetector(args.detector)
    cam = GradCAM(model, gradcam_layer(model, ck["backbone"])) if args.explain == "gradcam" else None

    src = Path(args.input)
    if src.suffix.lower() in VIDEO_EXTS:
        frames = sample_frames(src, args.frames)
    else:
        img = cv2.imread(str(src))
        if img is None:
            raise SystemExit(f"cannot read {src}")
        frames = [(0, img)]

    vis_dir = Path(args.save_vis) if args.save_vis else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    per_frame = []
    for idx, bgr in frames:
        if detector is None:
            crop = center_crop(bgr, ck["size"])
        else:
            boxes = detector.detect(bgr)
            if not boxes:
                continue
            crop = crop_face(bgr, boxes[0], args.margin, ck["size"])
        x = tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        heat = None
        if cam is not None:
            heat, p = cam(x)
        else:
            with torch.no_grad():
                p = torch.sigmoid(model(x)).item()
            if args.explain == "occlusion":
                heat = occlusion_map(model, x)
        per_frame.append({"frame": idx, "fake_prob": round(p, 4)})
        if vis_dir:
            out = overlay(crop, heat) if heat is not None else crop.copy()
            tag = f"{'FAKE' if p >= args.threshold else 'REAL'} {p:.2f}"
            cv2.putText(out, tag, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(out, tag, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imwrite(str(vis_dir / f"f{idx:05d}.png"), out)

    if not per_frame:
        raise SystemExit("no faces found; try --detector yunet or --detector none")
    probs = [f["fake_prob"] for f in per_frame]
    v = aggregate_videos(["clip"] * len(probs), [0] * len(probs), probs, args.threshold)["clip"]
    result = {
        "input": str(src),
        "verdict": "FAKE" if v["vote"] else "REAL",
        "fake_vote_fraction": round(v["vote_frac"], 3),
        "mean_fake_prob": round(v["mean_prob"], 4),
        "frames_with_face": len(per_frame),
        "per_frame": per_frame,
    }
    if vis_dir:
        (vis_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}, indent=2))
    return result


if __name__ == "__main__":
    main()
