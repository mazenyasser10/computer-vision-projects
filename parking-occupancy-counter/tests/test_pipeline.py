"""Fast unit tests (no downloads, no video): `python -m pytest -q` from the project folder."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from parking_counter.bays import Bay, bay_masks, load_bays, save_bays, subdivide_row
from parking_counter.detector import DetectorConfig, OccupancyDetector, fit_threshold
from parking_counter.evaluation import evaluate
from parking_counter.occupancy_log import OccupancyLogger, plot_occupancy, read_log
from parking_counter.pklot import read_pklot_xml
from parking_counter.smoothing import TemporalSmoother
from parking_counter.sources import timestamp_from_name


def _lot(n=4, car_in=()):
    """A tiny flat grey lot with n bays in a row; draw a textured 'car' in the given bays."""
    rng = np.random.default_rng(0)
    img = np.clip(100 + rng.normal(0, 2, (200, 60 * n + 40)), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    bays = [Bay(f"B{i + 1}", np.int32([[20 + 60 * i, 40], [80 + 60 * i, 40], [80 + 60 * i, 160], [20 + 60 * i, 160]]))
            for i in range(n)]
    for k in car_in:
        x = 20 + 60 * k
        cv2.rectangle(img, (x + 8, 50), (x + 52, 150), (20, 20, 20), -1)
        cv2.rectangle(img, (x + 12, 70), (x + 48, 90), (210, 210, 210), -1)
        cv2.rectangle(img, (x + 12, 115), (x + 48, 130), (210, 210, 210), -1)
    return img, bays


def test_subdivide_row_perspective():
    quad = np.float32([[100, 50], [300, 50], [400, 200], [0, 200]])  # trapezoid, far edge narrower
    bays = subdivide_row(quad, 4, prefix="A")
    assert [b.id for b in bays] == ["A1", "A2", "A3", "A4"]
    assert np.allclose(bays[0].polygon[0], [100, 50], atol=1)
    assert np.allclose(bays[-1].polygon[2], [400, 200], atol=1)


def test_bays_roundtrip(tmp_path):
    _, bays = _lot()
    save_bays(tmp_path / "b.json", bays, (280, 200))
    back, size = load_bays(tmp_path / "b.json")
    assert size == (280, 200) and [b.id for b in back] == [b.id for b in bays]
    m = bay_masks(back, (200, 280), shrink=0.2)
    assert all(mm.sum() < 60 * 120 for mm in m)


@pytest.mark.parametrize("method", ["edges", "refdiff", "hybrid"])
def test_detector_finds_cars(method):
    empty, bays = _lot()
    busy, _ = _lot(car_in=(1, 3))
    det = OccupancyDetector(bays, busy.shape, DetectorConfig(method=method))
    det.set_reference(empty)
    _, occ = det.process(busy)
    assert occ.tolist() == [False, True, False, True]


def test_mog2_with_warmup():
    empty, bays = _lot()
    busy, _ = _lot(car_in=(0,))
    det = OccupancyDetector(bays, busy.shape, DetectorConfig(method="mog2"))
    for _ in range(det.cfg.warmup_frames):
        det.warmup(empty)
    _, occ = det.process(busy)
    assert occ.tolist() == [True, False, False, False]


def test_smoother_ignores_blips():
    s = TemporalSmoother(1, alpha=0.3, min_hold=3)
    out = [s.update([0])[0] for _ in range(5)]
    out += [s.update([1])[0] for _ in range(2)]  # a car driving past: 2 frames
    out += [s.update([0])[0] for _ in range(5)]
    assert not any(out)
    out = [s.update([1])[0] for _ in range(15)]  # a car that parks
    assert out[-1]


def test_fit_threshold():
    scores = np.r_[np.linspace(0, 0.1, 50), np.linspace(0.2, 0.5, 50)]
    labels = np.r_[np.zeros(50), np.ones(50)]
    t, ba = fit_threshold(scores, labels)
    assert 0.1 < t <= 0.2 and ba == 1.0


def test_log_plot_and_evaluate(tmp_path):
    ids = ["A1", "A2", "A3"]
    t0 = datetime(2026, 12, 12, 8)
    with OccupancyLogger(tmp_path / "log.csv", ids, interval_s=60) as lg:
        for i in range(30):
            lg.log(t0 + timedelta(minutes=i), np.array([i > 5, i > 10, False]))
    ts, rate, got_ids, mat = read_log(tmp_path / "log.csv")
    assert got_ids == ids and len(ts) == 30 and rate[-1] == pytest.approx(2 / 3, abs=1e-3)
    assert (tmp_path / "c.png").exists() is False
    plot_occupancy(tmp_path / "log.csv", tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 1000

    for name, rows in (("p.csv", [[0, "", 1, 0], [1, "", 1, 1]]), ("g.csv", [[0, "", 1, 0], [1, "", 0, -1]])):
        with (tmp_path / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "timestamp", "A1", "A2"])
            w.writerows(rows)
    r = evaluate(tmp_path / "p.csv", tmp_path / "g.csv")
    assert r["confusion"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 0}  # the -1 cell is skipped


def test_pklot_xml(tmp_path):
    (tmp_path / "x.xml").write_text(
        '<?xml version="1.0"?><parking id="ufpr04">'
        '<space id="1" occupied="1"><contour><point x="1" y="1"/><point x="9" y="1"/><point x="9" y="9"/></contour></space>'
        '<space id="2"><contour><point x="1" y="1"/><point x="5" y="1"/><point x="5" y="5"/></contour></space>'
        "</parking>"
    )
    bays, labels = read_pklot_xml(tmp_path / "x.xml")
    assert [b.id for b in bays] == ["1", "2"] and labels == {"1": True, "2": None}


def test_timestamp_from_name():
    assert timestamp_from_name("2012-09-11_15_16_58.jpg") == datetime(2012, 9, 11, 15, 16, 58)
    assert timestamp_from_name("frame_001.jpg") is None
