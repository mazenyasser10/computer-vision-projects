"""Unit tests for segmentation, the classifiers and the reader (no datasets needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arabic_ocr import preprocess as P  # noqa: E402
from arabic_ocr.labels import LETTERS, NUM_CLASSES  # noqa: E402
from arabic_ocr.model import SmallCNN, build  # noqa: E402
from arabic_ocr.reader import Reader, edit_distance  # noqa: E402


def three_blobs(dark_on_light=True):
    """White page with three separate pen-stroke rings at x = 40, 120, 200."""
    img = np.full((80, 260), 255, np.uint8)
    for x in (40, 120, 200):
        cv2.ellipse(img, (x, 40), (12, 15), 0, 0, 360, 0, 4)
    return img if dark_on_light else 255 - img


def test_labels():
    assert NUM_CLASSES == len(LETTERS) == 29
    assert LETTERS[0] == "ا" and LETTERS[-1] == "ء"


def test_edit_distance():
    assert edit_distance("كتب", "كتب") == 0
    assert edit_distance("كتب", "كتاب") == 1
    assert edit_distance("", "abc") == 3


def test_binarize_marks_ink_for_both_polarities():
    for dark in (True, False):
        m = P.binarize(three_blobs(dark))
        assert m.dtype == np.uint8
        assert m[40, 28] == 255 and m[5, 5] == 0 and m[40, 40] == 0


def test_segment_orders_right_to_left():
    _, lines = P.segment(three_blobs())
    assert len(lines) == 1 and len(lines[0]) == 3
    xs = [b.x0 for b in lines[0]]
    assert xs == sorted(xs, reverse=True)


def test_model_input_shape():
    mask, lines = P.segment(three_blobs())
    x = P.to_model_input(mask, lines[0][0])
    assert x.shape == (32, 32) and x.dtype == np.uint8 and x.max() > 0


def test_models_output_shape():
    x = torch.zeros(2, 1, 32, 32)
    assert SmallCNN().eval()(x).shape == (2, NUM_CLASSES)
    assert build("resnet18").eval()(x).shape == (2, NUM_CLASSES)


class FixedNet(torch.nn.Module):
    """Always predicts the same class."""

    def __init__(self, cls):
        super().__init__()
        self.cls = cls

    def forward(self, x):
        out = torch.zeros(len(x), NUM_CLASSES)
        out[:, self.cls] = 10.0
        return out


def test_reader_and_lexicon():
    r = Reader(FixedNet(1), lexicon=["باب", "ببب"])  # class 1 = beh
    res = r.read(three_blobs())
    line = res["lines"][0]
    assert line["text"] == "ببب" and line["corrected"] == "ببب"
    assert len(line["conf"]) == 3


def test_reader_allowed_mask():
    r = Reader(FixedNet(28), allowed=range(28))  # hamza is excluded
    idx, _ = r.classify([np.zeros((32, 32), np.uint8)])
    assert idx[0] != 28
