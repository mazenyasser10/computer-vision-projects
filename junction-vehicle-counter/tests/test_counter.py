import numpy as np
import pytest

from junction_counter.counter import CountingLine, CrossingEvent, LineCounter, segments_intersect
from junction_counter.detector import Detection
from junction_counter.speed import GroundPlane
from junction_counter.tracker import CentroidTracker, TrackerConfig, iou


def test_crossing_direction():
    ln = CountingLine("h", (0, 100), (200, 100))  # drawn left -> right
    assert ln.crossing((50, 90), (50, 110)) == "-"   # moving down the image
    assert ln.crossing((50, 110), (50, 90)) == "+"   # moving up
    assert ln.crossing((50, 80), (50, 95)) is None
    assert ln.crossing((250, 90), (250, 110)) is None  # past the end of the segment


def test_point_on_line_counts_once():
    ln = CountingLine("h", (0, 100), (200, 100))
    steps = [(50, 95), (50, 100), (50, 100), (50, 105)]
    hits = [ln.crossing(a, b) for a, b in zip(steps, steps[1:])]
    assert [h for h in hits if h] == ["-"]


def test_segments_intersect_parallel():
    assert not segments_intersect((0, 0), (10, 0), (0, 5), (10, 5))


def test_line_counter_once_per_track_and_relabel():
    lc = LineCounter([CountingLine("h", (0, 100), (200, 100))])
    assert len(lc.check(1, (50, 90), (50, 110))) == 1
    assert lc.check(1, (50, 110), (50, 90)) == []      # same track, same line: ignored
    lc.record(CrossingEvent(5, 0.2, 1, "h", "-", "car", 0.6))
    lc.relabel(1, "bus", 0.9)
    assert lc.summary()["by_class"] == {"bus": 1}
    assert lc.summary()["by_line"] == {"h": {"-": {"bus": 1}}}


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_tracker_keeps_ids_for_two_vehicles():
    tr = CentroidTracker(TrackerConfig(min_hits=1))
    ids = set()
    for f in range(20):
        dets = [Detection(10 + 5 * f, 50, 30, 15, 400), Detection(300 - 5 * f, 150, 30, 15, 400)]
        for t in tr.update(dets, f):
            ids.add(t.track_id)
    assert ids == {1, 2}


def test_tracker_survives_missed_frames():
    tr = CentroidTracker(TrackerConfig(min_hits=1, max_missed=3))
    for f in range(10):
        dets = [] if f in (4, 5) else [Detection(10 + 6 * f, 50, 30, 15, 400)]
        tr.update(dets, f)
    assert list(tr.tracks) == [1]


def test_ground_plane_speed():
    gp = GroundPlane([[0, 0], [100, 0], [100, 100], [0, 100]], [[0, 0], [10, 0], [10, 10], [0, 10]])
    # 1 px/frame at 25 fps and 0.1 m/px = 2.5 m/s = 9 km/h
    samples = [(f, 10.0, 10.0 + f) for f in range(12)]
    assert gp.speed_kmh(samples, fps=25) == pytest.approx(9.0, rel=1e-3)
    assert gp.speed_kmh(samples[:2], fps=25) is None
