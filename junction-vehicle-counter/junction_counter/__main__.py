"""Command line: python -m junction_counter {run,preview,harvest,synth-eval,train} ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .classifier import CNNClassifier, SizeClassifier
from .pipeline import JunctionCounter, SceneConfig, iter_frames, run_video


def make_classifier(scene: SceneConfig, checkpoint: str | None):
    if checkpoint:
        return CNNClassifier(checkpoint)
    print("no --classifier given: using the size-based baseline", file=sys.stderr)
    return SizeClassifier(**scene.size_classifier)


def cmd_run(a) -> None:
    scene = SceneConfig.load(a.scene)
    clf = make_classifier(scene, a.classifier)
    snaps = [int(s) for s in a.snapshot.split(",")] if a.snapshot else []
    s = run_video(a.video, scene, clf, a.out, write_video=not a.no_video,
                  max_frames=a.max_frames, snapshot_frames=snaps)
    s.pop("_events", None)
    print(json.dumps(s, indent=2))


def cmd_preview(a) -> None:
    """Draw the scene's lines / ROI on one frame, to check a config before a long run."""
    scene = SceneConfig.load(a.scene)
    for i, frame in enumerate(iter_frames(a.video, scene.scale)):
        if i == a.frame:
            jc = JunctionCounter(scene, SizeClassifier(), 25.0)
            cv2.imwrite(a.out, jc.draw(frame, []))
            print(f"wrote {a.out} ({frame.shape[1]}x{frame.shape[0]} after scale {scene.scale})")
            return
    sys.exit("video shorter than --frame")


def cmd_harvest(a) -> None:
    """Save the largest crop of every tracked vehicle, to label by hand (sort into class
    folders) and add to the training set. This is how local Cairo data gets in."""
    scene = SceneConfig.load(a.scene)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jc = JunctionCounter(scene, SizeClassifier(), 25.0)
    jc.clear_crops = False
    stem = Path(a.video).stem
    n = 0
    done = 0
    for i, frame in enumerate(iter_frames(a.video, scene.scale)):
        if a.max_frames and i >= a.max_frames:
            break
        jc.process(frame)
        for t in jc.tracker.finished[done:]:
            if t.hits >= a.min_hits and t.crops:
                cv2.imwrite(str(out / f"{stem}_t{t.track_id:05d}.jpg"), t.crops[0][1])
                n += 1
            t.crops.clear()
        done = len(jc.tracker.finished)
    print(f"saved {n} crops to {out}; sort them into <root>/train|val|test/<class>/")


def cmd_synth_eval(a) -> None:
    from .evaluate import score
    from .synthetic import SyntheticJunction, homography_points, scene_lines

    scene = SceneConfig(lines=scene_lines(), homography=homography_points(),
                        detector=dict(min_area=60, close_ksize=5, dilate_iter=0),
                        tracker=dict(max_distance=40, min_hits=2),
                        size_classifier=dict(motorcycle_max_area=250, car_max_area=900,
                                             truck_max_area=1500))
    results = []
    for seed in range(a.seeds):
        sim = SyntheticJunction(n_frames=a.frames, seed=seed)
        jc = JunctionCounter(scene, SizeClassifier(**scene.size_classifier), sim.fps)
        writer = None
        for i, frame in enumerate(sim.frames()):
            active = jc.process(frame)
            if a.video and seed == 0:
                vis = jc.draw(frame, active)
                if writer is None:
                    writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), sim.fps,
                                             vis.shape[1::-1])
                writer.write(vis)
            if a.snapshot and seed == 0 and i == a.snapshot:
                cv2.imwrite(str(Path(a.video or "synthetic.mp4").with_suffix(".jpg")), jc.draw(frame, active))
        if writer:
            writer.release()
        jc.finish()
        pred = [{"frame": e.frame, "line": e.line, "direction": e.direction, "label": e.label}
                for e in jc.counter.events]
        sc = score(pred, sim.crossings, ["bus", "car", "motorcycle", "truck"])
        # speed error on matched events
        errs = []
        for e in jc.counter.events:
            if e.speed_kmh is None:
                continue
            gts = [c for c in sim.crossings if c["line"] == e.line and c["direction"] == e.direction
                   and abs(c["frame"] - e.frame) <= 15]
            if gts:
                g = min(gts, key=lambda c: abs(c["frame"] - e.frame))
                errs.append(abs(e.speed_kmh - sim.speeds_kmh[g["vid"]]) / sim.speeds_kmh[g["vid"]])
        sc["speed_median_rel_error"] = round(float(sorted(errs)[len(errs) // 2]), 3) if errs else None
        sc["seed"] = seed
        results.append(sc)
        print(json.dumps({k: sc[k] for k in ("seed", "gt_crossings", "pred_crossings",
                                              "detection_recall", "detection_precision",
                                              "class_accuracy_on_matched",
                                              "speed_median_rel_error")}))
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m junction_counter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="count and classify vehicles in a video")
    r.add_argument("video")
    r.add_argument("--scene", required=True, help="scene JSON: lines, ROI, homography, tuning")
    r.add_argument("--classifier", help="checkpoint from `train` (default: size baseline)")
    r.add_argument("--out", default="outputs/run")
    r.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    r.add_argument("--max-frames", type=int)
    r.add_argument("--snapshot", help="comma-separated frame numbers to save as JPG + mask")
    r.set_defaults(fn=cmd_run)

    p = sub.add_parser("preview", help="draw the scene config on one frame")
    p.add_argument("video")
    p.add_argument("--scene", required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--out", default="preview.jpg")
    p.set_defaults(fn=cmd_preview)

    h = sub.add_parser("harvest", help="save one crop per tracked vehicle for labelling")
    h.add_argument("video")
    h.add_argument("--scene", required=True)
    h.add_argument("--out", default="data/harvest/unlabelled")
    h.add_argument("--min-hits", type=int, default=8)
    h.add_argument("--max-frames", type=int)
    h.set_defaults(fn=cmd_harvest)

    s = sub.add_parser("synth-eval", help="score the counter on synthetic junctions")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--frames", type=int, default=1500)
    s.add_argument("--video", help="write the annotated run of seed 0 here")
    s.add_argument("--snapshot", type=int, help="frame of seed 0 to save as JPG next to --video")
    s.add_argument("--out", help="JSON file for the full results")
    s.set_defaults(fn=cmd_synth_eval)

    t = sub.add_parser("train", help="transfer-learn the vehicle classifier", add_help=False)
    t.set_defaults(fn=None)

    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "train":
        from .train import main as train_main
        return train_main(argv[1:])
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
