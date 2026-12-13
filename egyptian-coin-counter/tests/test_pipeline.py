import numpy as np
import pytest

from coin_counter.calibration import calibrate_with_aruco
from coin_counter.denominations import EGYPTIAN_COINS, by_name
from coin_counter.pipeline import CoinCounter, _fit_circle_trimmed
from make_synthetic import make_image


@pytest.mark.parametrize("seed", range(5))
def test_total_matches_ground_truth(seed):
    img, gt = make_image(np.random.default_rng(seed))
    res = CoinCounter().count(img)
    assert len(res.coins) == len(gt["coins"])
    assert res.total_egp == pytest.approx(gt["total_egp"], abs=1e-6)


def test_marker_calibration_close_to_truth():
    img, gt = make_image(np.random.default_rng(42))
    calib = calibrate_with_aruco(img, gt["marker_side_mm"])
    assert calib.px_per_mm == pytest.approx(gt["px_per_mm"], rel=0.02)


def test_missing_marker_raises():
    with pytest.raises(ValueError):
        CoinCounter().count(np.full((480, 640, 3), 200, np.uint8))


def test_known_scale_skips_marker():
    img, gt = make_image(np.random.default_rng(3))
    res = CoinCounter(use_color=False).count(img, px_per_mm=gt["px_per_mm"])
    assert res.total_egp == pytest.approx(gt["total_egp"], abs=1e-6)


def test_color_classes_measured():
    rng = np.random.default_rng(11)
    img, gt = make_image(rng, n_coins=12)
    counter = CoinCounter()
    res = counter.count(img)
    for t in gt["coins"]:
        c = min(res.coins, key=lambda c: np.hypot(c.x - t["x"], c.y - t["y"]))
        assert c.color == by_name(t["denomination"]).color


def test_color_check_resolves_bad_calibration():
    """With a mis-scaled marker, colour beats size-only on gold/bimetal coins."""
    rng = np.random.default_rng(5)
    acc = {True: [0, 0], False: [0, 0]}
    for _ in range(8):
        img, gt = make_image(rng, calib_error=0.06)
        for use_color in (True, False):
            res = CoinCounter(use_color=use_color).count(img)
            for t in gt["coins"]:
                c = min(res.coins, key=lambda c: np.hypot(c.x - t["x"], c.y - t["y"]))
                acc[use_color][0] += c.denomination is not None and c.denomination.name == t["denomination"]
                acc[use_color][1] += 1
    with_color = acc[True][0] / acc[True][1]
    size_only = acc[False][0] / acc[False][1]
    assert with_color > size_only
    assert with_color >= 0.9


def test_circle_fit_ignores_outliers():
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    pts = np.column_stack([100 + 40 * np.cos(a), 80 + 40 * np.sin(a)])
    pts[:10] += 15  # e.g. rays that hit a touching neighbour
    cx, cy, r = _fit_circle_trimmed(pts)
    assert (cx, cy, r) == pytest.approx((100, 80, 40), abs=0.5)


def test_denominations_sorted_and_unique():
    ds = [d.diameter_mm for d in EGYPTIAN_COINS]
    assert ds == sorted(ds) and len(set(ds)) == len(ds)


def test_relief_circles_inside_a_coin_are_dropped():
    from coin_counter.pipeline import CoinCounter as C
    big = (100.0, 100.0, 50.0)
    inner = (110.0, 95.0, 12.0)       # digit / portrait inside the coin
    rim = (145.0, 100.0, 10.0)        # sits on the coin edge
    touching = (175.0, 100.0, 25.0)   # a real neighbour touching the coin
    kept = C._suppress_nested([inner, big, rim, touching])
    assert big in kept and touching in kept
    assert inner not in kept and rim not in kept


def test_auto_scale_without_marker():
    """Without a marker, gold/bimetal coins set the scale."""
    img, gt = make_image(np.random.default_rng(8), n_coins=10)
    img[:330, :330] = img[400, 1200]  # paint out the marker
    gt_coins = [t for t in gt["coins"] if t["x"] > 360 or t["y"] > 360]
    res = CoinCounter().count(img, auto_scale=True)
    assert len(res.coins) == len(gt_coins)
    names = sorted(c.denomination.name for c in res.coins if c.denomination)
    assert names == sorted(t["denomination"] for t in gt_coins)
