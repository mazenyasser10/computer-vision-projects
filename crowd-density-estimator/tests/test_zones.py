import json

import numpy as np
import pytest

from crowd.safety import SafetyConfig
from crowd.zones import (ALERT, CLEAR, WATCH, HeatMemory, Zone, ZoneAlarm, crowd_flow, load_zones,
                         read_zones, zone_areas_m2, zone_masks)


def test_zone_needs_exactly_one_limit():
    with pytest.raises(ValueError):
        Zone("a", [[0, 0], [1, 0], [1, 1]])
    with pytest.raises(ValueError):
        Zone("a", [[0, 0], [1, 0], [1, 1]], limit_ppm2=2, limit_people=3)


def test_load_zones_rescales_to_frame(tmp_path):
    p = tmp_path / "z.json"
    p.write_text(json.dumps({"size": [100, 50], "zones": [
        {"name": "gate", "polygon": [[10, 10], [50, 10], [50, 40]], "limit_people": 5}]}))
    (z,) = load_zones(p, (200, 100))
    assert z.polygon.tolist() == [[20, 20], [100, 20], [100, 80]]
    assert z.limit == 5 and z.unit == "people"


def test_zone_count_area_and_density():
    cfg = SafetyConfig(px_per_m_top=10, px_per_m_bottom=10)  # 100 px per m²
    dens = np.zeros((100, 200), np.float32)
    dens[20:40, 20:40] = 6 / 400          # 6 people in the left square
    dens[20:40, 120:140] = 1 / 400        # 1 person in the right one
    zones = [Zone("left", [[0, 0], [99, 0], [99, 99], [0, 99]], limit_ppm2=0.5),
             Zone("right", [[100, 0], [199, 0], [199, 99], [100, 99]], limit_people=2)]
    masks = zone_masks(zones, dens.shape)
    areas = zone_areas_m2(masks, cfg)
    assert areas[0] == pytest.approx(100.0, rel=1e-3)  # 100x100 px at 10 px/m
    left, right = read_zones(dens, zones, masks, areas)
    assert left.count == pytest.approx(6, rel=1e-4)
    assert left.ppm2 == pytest.approx(0.06, rel=1e-3)
    assert left.value == pytest.approx(left.ppm2) and left.fill == pytest.approx(0.12, rel=1e-3)
    assert right.value == pytest.approx(1, rel=1e-4) and right.fill == pytest.approx(0.5, rel=1e-4)


def test_alarm_needs_dwell_time_and_has_hysteresis():
    a = ZoneAlarm(limit=10, hold_s=2.0)
    assert a.update(0.0, 5) == CLEAR
    assert a.update(0.5, 8) == WATCH          # 70% of the limit
    assert a.update(1.0, 11) == WATCH         # over, but not for long enough
    assert a.update(2.5, 12) == WATCH
    assert a.update(3.0, 12) == ALERT         # 2 s over the limit
    assert a.events == [(1.0, "alert")]
    assert a.update(3.5, 9.0) == ALERT        # just under the limit is not enough to clear
    assert a.update(4.0, 8.0) == ALERT        # under 85%, clock starts
    assert a.update(5.9, 8.0) == ALERT
    assert a.update(6.0, 8.0) == WATCH        # 2 s under 85% -> cleared, still near the limit
    assert a.events[-1] == (6.0, "cleared")


def test_short_spike_does_not_alert():
    a = ZoneAlarm(limit=10, hold_s=3.0)
    for t, v in [(0, 12), (1, 12), (2, 4), (3, 12), (4, 12), (5, 4)]:
        a.update(t, v)
    assert a.state != ALERT and a.events == []


def test_heat_memory_half_life_and_dwell():
    m = HeatMemory(half_life_s=1.0)
    zero, one = np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)
    m.update(0.0, zero)
    live = m.update(1.0, one)
    assert live[0, 0] == pytest.approx(0.5)   # one half-life later, halfway to the new value
    m.update(3.0, zero)
    # density 1 for 1 s, then 0 for 2 s -> time average 1/3
    assert m.dwell[0, 0] == pytest.approx(1 / 3)


def test_crowd_flow_follows_moving_blob():
    rng = np.random.default_rng(0)
    tex = (rng.random((40, 40)) * 255).astype(np.uint8)
    a = np.zeros((120, 160), np.uint8); b = a.copy()
    a[40:80, 40:80] = tex
    b[40:80, 44:84] = tex                     # moved 4 px to the right
    dens = np.zeros(a.shape, np.float32); dens[40:80, 40:84] = 1 / 1760
    arrows = crowd_flow(a, b, dens, cell=40, min_people=0.1)
    assert arrows, "expected at least one arrow where the blob is"
    dx = np.average([q[2] for q in arrows], weights=[q[4] for q in arrows])
    dy = np.average([q[3] for q in arrows], weights=[q[4] for q in arrows])
    assert dx > 2 and abs(dy) < 1
    assert crowd_flow(a, a, dens, cell=40) == []          # nothing moves
    assert crowd_flow(a, b, np.zeros_like(dens), cell=40) == []  # nobody there


def test_remove_static_keeps_only_what_comes_and_goes():
    from crowd.zones import median_background, remove_static
    static = np.zeros((10, 10), np.float32); static[2, 2] = 0.5     # a sign the model mistakes for a head
    frame = static.copy(); frame[7, 7] = 1.0                        # plus one real person
    out = remove_static(frame, static)
    assert out.sum() == pytest.approx(1.0) and out.min() >= 0
    assert remove_static(frame, None) is frame
    walkers = [np.full((4, 4, 3), 100, np.uint8) for _ in range(5)]
    walkers[1][0, 0] = 255                                          # a passer-by in one frame only
    assert median_background(walkers)[0, 0, 0] == 100
