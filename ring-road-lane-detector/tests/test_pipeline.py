import numpy as np

from lanedet import DetectorConfig, LaneDetector
from lanedet.pipeline import split_left_right, fit_side
from lanedet.synth import SynthConfig, render_frame


def test_slope_split():
    segs = np.array([[100, 500, 300, 300],   # left: x up, y down -> negative slope
                     [800, 500, 600, 300],   # right
                     [100, 400, 800, 405]])  # near-horizontal clutter
    left, right = split_left_right(segs, 960, DetectorConfig())
    assert len(left) == 1 and len(right) == 1


def test_fit_side_recovers_line():
    # x = -1.0 * y + 600
    segs = np.array([[100.0, 500.0, 300.0, 300.0], [200.0, 400.0, 250.0, 350.0]])
    line = fit_side(segs)
    assert abs(line.m + 1.0) < 1e-6 and abs(line.b - 600) < 1e-6


def _score(night: bool):
    c = SynthConfig(night=night, seconds=3, seed=1)
    rng = np.random.default_rng(1)
    cfg = DetectorConfig()
    if night:
        cfg.use_clahe = cfg.use_color_mask = True
        cfg.canny_low, cfg.canny_high = 30, 90
    det = LaneDetector(cfg)
    errs, found = [], 0
    for i in range(int(c.seconds * c.fps)):
        img, gt = render_frame(i / c.fps, c, rng)
        r = det.process(img)
        if r.offset_m is not None:
            found += 1
            errs.append(abs(r.offset_m - gt["offset_m"]))
    return found / (c.seconds * c.fps), float(np.mean(errs))


def test_day_synthetic_offset_accuracy():
    rate, mae = _score(night=False)
    assert rate > 0.95 and mae < 0.2


def test_night_synthetic_offset_accuracy():
    rate, mae = _score(night=True)
    assert rate > 0.9 and mae < 0.25
