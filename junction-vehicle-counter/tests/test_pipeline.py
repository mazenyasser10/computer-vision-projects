import numpy as np
import pytest

from junction_counter.classifier import SizeClassifier, letterbox, preprocess
from junction_counter.detector import DetectorConfig, VehicleDetector
from junction_counter.evaluate import match_events, score
from junction_counter.pipeline import JunctionCounter, SceneConfig
from junction_counter.synthetic import SyntheticJunction, homography_points, scene_lines


def test_detector_finds_moving_box_and_ignores_lighting():
    det = VehicleDetector(DetectorConfig(min_area=50, warmup_frames=5, close_ksize=5))
    rng = np.random.default_rng(0)
    bg = rng.integers(80, 120, (120, 160, 3)).astype(np.uint8)
    car = rng.integers(0, 255, (20, 30, 3)).astype(np.uint8)  # textured, like a real vehicle
    found = []
    for f in range(30):
        frame = bg.copy()
        if f >= 10:
            x = 10 + 6 * (f - 10)
            frame[50:70, x:x + 30] = car
        # global brightness change halfway: must not create a frame-sized blob
        if f >= 20:
            frame = np.clip(frame.astype(int) * 1.3, 0, 255).astype(np.uint8)
        found.append(det.detect(frame))
    assert found[15] and len(found[15]) == 1
    assert all(len(d) <= 1 for d in found)
    assert all(d.w < 80 for ds in found for d in ds)


def test_letterbox_keeps_aspect():
    img = np.zeros((50, 200, 3), np.uint8)
    sq = letterbox(img, 100)
    assert sq.shape == (100, 100, 3)
    assert preprocess([img, img], 64).shape == (2, 3, 64, 64)


def test_match_events_tolerance():
    gt = [{"frame": 10, "line": "a", "direction": "+", "label": "car"}]
    pred = [{"frame": 18, "line": "a", "direction": "+", "label": "bus"}]
    pairs, fp, fn = match_events(pred, gt, tol_frames=5)
    assert not pairs and fp and fn
    s = score(pred, gt, ["bus", "car"], tol_frames=10)
    assert s["detection_recall"] == 1.0 and s["class_accuracy_on_matched"] == 0.0


def test_synthetic_junction_end_to_end():
    sim = SyntheticJunction(n_frames=700, seed=1)
    scene = SceneConfig(lines=scene_lines(), homography=homography_points(),
                        detector=dict(min_area=60, close_ksize=5, dilate_iter=0),
                        tracker=dict(max_distance=40, min_hits=2))
    jc = JunctionCounter(scene, SizeClassifier(250, 900, 1500), sim.fps)
    for frame in sim.frames():
        jc.process(frame)
    jc.finish()
    pred = [{"frame": e.frame, "line": e.line, "direction": e.direction, "label": e.label}
            for e in jc.counter.events]
    s = score(pred, sim.crossings, ["bus", "car", "motorcycle", "truck"])
    assert s["gt_crossings"] > 30
    assert s["detection_recall"] >= 0.75
    assert s["detection_precision"] >= 0.85
    assert s["class_accuracy_on_matched"] >= 0.8
    speeds = [e.speed_kmh for e in jc.counter.events if e.speed_kmh]
    assert speeds and 15 < np.median(speeds) < 65
