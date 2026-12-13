import numpy as np
import pytest

from crowd.data import block_sum, density_map
from crowd.safety import CAUTION, OVERCROWDED, SAFE, SafetyConfig, analyse
from monitor_video import RateTracker, trend_label


def test_density_map_preserves_count_including_border_points():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(0, 200, 300), rng.uniform(0, 150, 300)].astype(np.float32)
    pts[:5] = [[0, 0], [199.5, 149.5], [0, 149], [199, 0], [100, 0]]
    for adaptive in (True, False):
        d = density_map((150, 200), pts, adaptive=adaptive)
        assert d.sum() == pytest.approx(300, rel=1e-4)


def test_points_outside_image_are_ignored():
    d = density_map((50, 50), np.array([[10, 10], [80, 10], [-1, 5]], np.float32))
    assert d.sum() == pytest.approx(1, rel=1e-4)


def test_block_sum_keeps_count():
    d = np.random.default_rng(1).random((64, 96)).astype(np.float32)
    assert block_sum(d, 8).sum() == pytest.approx(d.sum(), rel=1e-5)
    assert block_sum(d, 8).shape == (8, 12)


def test_levels_follow_people_per_square_metre():
    cfg = SafetyConfig(px_per_m_top=10, px_per_m_bottom=10, smooth_m=0.2)
    # 10 px/m -> 100 px per m². Three bands at 1, 3 and 6 people/m².
    dens = np.zeros((90, 300), np.float32)
    dens[:, :100] = 1 / 100
    dens[:, 100:200] = 3 / 100
    dens[:, 200:] = 6 / 100
    rep = analyse(dens, cfg)
    assert rep.levels[45, 40] == SAFE
    assert rep.levels[45, 150] == CAUTION
    assert rep.levels[45, 260] == OVERCROWDED
    assert rep.overall == OVERCROWDED
    assert rep.count == pytest.approx(dens.sum())


def test_empty_scene_is_safe():
    rep = analyse(np.zeros((100, 100), np.float32))
    assert rep.overall == SAFE and rep.count == 0


def test_rate_tracker_measures_linear_growth():
    tr = RateTracker(window_s=10, ema=1.0)
    for i in range(21):
        t = i * 0.5
        rates = tr.update(t, count=100 + 2 * t)  # +2 people per second
    assert rates["count"] == pytest.approx(120, rel=1e-3)  # people per minute


def test_trend_labels():
    assert trend_label(30, 10, 25) == "RISING FAST"
    assert trend_label(12, 10, 25) == "RISING"
    assert trend_label(0, 10, 25) == "STEADY"
    assert trend_label(-15, 10, 25) == "FALLING"


def test_light_model_output_stride():
    torch = pytest.importorskip("torch")
    from crowd.model import LightDensityNet

    y = LightDensityNet()(torch.zeros(1, 3, 128, 192))
    assert y.shape == (1, 1, 16, 24)
