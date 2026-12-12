"""End-to-end tests on a small synthetic (ray-traced) dataset."""

import json

import numpy as np
import pytest

from produce_sizer import grading
from produce_sizer.cli import evaluate
from produce_sizer.measure import feret_diameters
from produce_sizer.reference import order_corners
from produce_sizer.segmentation import otsu
from produce_sizer.synthetic import make_dataset


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    make_dataset(root, n_calib=10, n_scenes=3, seed=1)
    return root


def test_calibration_and_sizes(synth):
    rep = evaluate(synth, verbose=False)
    assert rep["calibration_rms_px"] < 0.5
    assert rep["focal_error_pct"] < 1.0
    assert rep["detected"] == rep["items"]
    assert rep["width_mae_mm"] < 2.0
    assert rep["length_mape_pct"] < 6.0


def test_height_correction_helps(synth):
    on = evaluate(synth, height_model="round", verbose=False)
    off = evaluate(synth, height_model="none", verbose=False)
    assert on["width_mae_mm"] < off["width_mae_mm"]
    assert off["width_bias_mm"] > 0  # uncorrected silhouettes are magnified


def test_feret_on_rectangle():
    pts = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], float)
    dmax, dmin, _ = feret_diameters(pts)
    assert dmax == pytest.approx(50.0)
    assert dmin == pytest.approx(30.0)


def test_otsu_bimodal():
    v = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8)
    t, eta = otsu(v)
    assert 40 < t < 200 and eta > 0.99


def test_order_corners():
    pts = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], float)
    assert order_corners(pts).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_centroid_grader(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for label, hue in (("red", 35), ("green", 130)):
        for _ in range(10):
            f = {k: rng.normal(0, 1) for k in grading.COLOR_FEATURES}
            f["hue_ab_deg"] = hue + rng.normal(0, 3)
            rows.append({**f, "label": label})
    path = tmp_path / "m.csv"
    keys = list(rows[0])
    path.write_text(",".join(keys) + "\n" + "\n".join(",".join(str(r[k]) for k in keys) for r in rows))
    model = grading.train_centroids(path, features=("hue_ab_deg",))
    assert model["loo_accuracy"] == 1.0
    assert grading.predict_centroids(model, {"hue_ab_deg": 40.0})[0] == "red"
    json.dumps(model)


def test_real_sample_ruler():
    """Real CC BY-SA photo (Wikimedia Commons): 3 touching Roma tomatoes."""
    from pathlib import Path

    import cv2

    from produce_sizer.pipeline import SizerConfig, measure_photo

    img = cv2.imread(str(Path(__file__).parents[1] / "samples" / "roma_tomatoes_ruler.jpg"))
    cfg = SizerConfig(scale_line=(42, 670, 932.5, 670, 170), split_touching=True,
                      min_item_mm=40, profile="tomato")
    res = measure_photo(img, None, cfg)
    assert len(res.items) == 3
    for it in res.items:
        assert 60 < it["length_mm"] < 95
        assert 38 < it["width_mm"] < 65
        assert it["ripeness"] == "red"
