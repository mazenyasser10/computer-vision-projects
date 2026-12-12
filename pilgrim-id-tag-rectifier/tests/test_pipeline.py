import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rectifier import ISPConfig, estimate_size, find_quad, order_corners, process, rectify  # noqa: E402
from rectifier.isp import flatten_illumination, gray_world, shades_of_gray  # noqa: E402
from rectifier.ocr import cer, char_accuracy, levenshtein, tesseract_available, word_recall  # noqa: E402
from rectifier.synth import make_sample  # noqa: E402
from rectifier.warp import ID1_ASPECT  # noqa: E402


def test_order_corners_any_input_order():
    pts = np.array([[10, 10], [100, 12], [98, 60], [8, 58]], np.float32)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        np.testing.assert_allclose(order_corners(pts[perm]), pts)


def test_estimate_size_snaps_to_id1():
    c = np.array([[0, 0], [856, 0], [856, 550], [0, 550]], np.float32)  # 1.556, within 8% of ID-1
    w, h = estimate_size(c, out_long=1000)
    assert w == 1000 and abs(w / h - ID1_ASPECT) < 0.01


def test_rectify_recovers_known_homography():
    card = np.zeros((200, 320, 3), np.uint8)
    cv2.rectangle(card, (40, 40), (120, 120), (255, 255, 255), -1)
    dst = np.array([[100, 80], [500, 120], [480, 400], [90, 360]], np.float32)
    src = np.array([[0, 0], [319, 0], [319, 199], [0, 199]], np.float32)
    scene = cv2.warpPerspective(card, cv2.getPerspectiveTransform(src, dst), (640, 480))
    back = rectify(scene, dst, size=(320, 200))
    assert np.mean(np.abs(back.astype(int) - card.astype(int))) < 12


@pytest.mark.parametrize("seed", range(6))
def test_detection_on_synthetic(seed):
    s = make_sample(np.random.default_rng(seed))
    q = find_quad(s.image)
    assert q is not None
    err = np.linalg.norm(q.corners - s.corners, axis=1).mean()
    diag = np.linalg.norm(s.corners[2] - s.corners[0])
    assert err / diag < 0.03


def test_white_balance_removes_cast():
    img = np.full((50, 50, 3), (120, 160, 200), np.uint8)  # warm cast, BGR
    for f in (gray_world, shades_of_gray):
        out = f(img).reshape(-1, 3).mean(0)
        assert np.ptp(out) < 3


def test_shading_correction_flattens_shadow():
    img = np.full((300, 480, 3), 230, np.uint8)
    img[:, 240:] = 80                                # hard shadow over the right half
    cv2.putText(img, "TEXT", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    flat = cv2.cvtColor(flatten_illumination(img), cv2.COLOR_BGR2GRAY)
    assert abs(int(np.median(flat[:, :200])) - int(np.median(flat[:, 280:]))) < 15


def test_process_shapes():
    s = make_sample(np.random.default_rng(3))
    r = process(s.image, isp=ISPConfig(clahe=True))
    assert r.ok and r.enhanced.shape == r.rectified.shape
    assert {"detected", "rectified", "white_balance", "shading", "clahe"} <= set(r.stages)


def test_text_metrics():
    assert levenshtein("kitten", "sitting") == 3
    assert cer("NAME: AHMED", "name:  ahmed") == 0
    assert char_accuracy("", "abc") == 0
    assert word_recall("Date of BIRTH", ["BIRTH", "EXPIRY"]) == 0.5


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract not installed")
def test_ocr_improves_after_pipeline():
    s = make_sample(np.random.default_rng(11), kind="id")
    from rectifier.ocr import run_ocr
    raw = char_accuracy(run_ocr(s.image), s.text)
    r = process(s.image, corners=s.corners)
    assert char_accuracy(run_ocr(r.enhanced), s.text) > raw
