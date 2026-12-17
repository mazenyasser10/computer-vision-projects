"""Unit tests for the classical features, class lists and metrics (no datasets needed)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafcls.classes import CLASSES, PLANTDOC_FOLDERS, PLANTVILLAGE_FOLDERS  # noqa: E402
from leafcls.cnn import make_head  # noqa: E402
from leafcls.evaluate import report  # noqa: E402
from leafcls.features import extract, leaf_mask  # noqa: E402


def leaf_image(spots=False, seed=0):
    """Grey background with a green ellipse 'leaf', optionally with brown spots."""
    rng = np.random.default_rng(seed)
    img = np.full((300, 300, 3), 200, np.uint8)
    cv2.ellipse(img, (150, 150), (100, 60), 30, 0, 360, (40, 150, 50), -1)
    if spots:
        for _ in range(25):
            x, y = rng.integers(90, 210, 2)
            cv2.circle(img, (int(x), int(y)), 5, (30, 60, 110), -1)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_classes():
    assert len(CLASSES) == 10 and CLASSES[-1] == "healthy"
    assert set(PLANTDOC_FOLDERS) <= set(PLANTVILLAGE_FOLDERS)
    assert len(PLANTDOC_FOLDERS) == 8


def test_leaf_mask_finds_the_leaf():
    m = leaf_mask(leaf_image())
    assert m[150, 150] == 255 and m[5, 5] == 0
    ellipse_area = np.pi * 100 * 60
    assert 0.8 < (m > 0).sum() / ellipse_area < 1.2


def test_leaf_mask_never_empty():
    m = leaf_mask(np.full((100, 100, 3), 128, np.uint8))
    assert (m > 0).mean() > 0.05


def test_features_fixed_length_and_informative():
    a, b = extract(leaf_image()), extract(leaf_image(spots=True))
    assert a.shape == b.shape and a.ndim == 1 and a.dtype == np.float32
    assert np.isfinite(a).all()
    assert np.linalg.norm(a - extract(leaf_image(seed=1))) < np.linalg.norm(a - b)


def test_head_shape():
    assert make_head(1280, len(CLASSES)).eval()(torch.zeros(3, 1280)).shape == (3, 10)


def test_report_writes_json_and_figure(tmp_path):
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 9]
    res = report("unit", y_true, y_pred, out_dir=tmp_path)
    assert res["n"] == 5 and abs(res["accuracy"] - 0.6) < 1e-9
    assert json.loads((tmp_path / "unit.json").read_text())["accuracy"] == res["accuracy"]
    assert (tmp_path / "unit_confusion.png").exists()
