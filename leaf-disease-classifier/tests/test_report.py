"""Tests for the severity score, the advice table and the farmer report (no datasets needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafcls.advice import ADVICE  # noqa: E402
from leafcls.classes import CLASSES  # noqa: E402
from leafcls.report import build, to_html  # noqa: E402
from leafcls.severity import border_fraction, fill_holes, grade_of, measure  # noqa: E402


def leaf_with_spots(radius=0, n=0, bg=(170, 160, 165), seed=0):
    """Green ellipse leaf on a grey-purple background, with n brown spots."""
    rng = np.random.default_rng(seed)
    img = np.full((400, 400, 3), bg, np.uint8)
    cv2.ellipse(img, (200, 200), (150, 90), 20, 0, 360, (45, 150, 60), -1)
    spots = np.zeros(img.shape[:2], np.uint8)
    for _ in range(n):
        while True:
            x, y = rng.integers(110, 290, 2)
            # keep spots well inside the ellipse
            dx, dy = x - 200, y - 200
            c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
            u, v = dx * c + dy * s, -dx * s + dy * c
            if (u / 130) ** 2 + (v / 70) ** 2 < 1:
                break
        cv2.circle(spots, (int(x), int(y)), radius, 255, -1)
    img[spots > 0] = (30, 70, 120)          # brown (BGR)
    noise = rng.normal(0, 3, img.shape)
    leaf_area = np.pi * 150 * 90
    return np.clip(img + noise, 0, 255).astype(np.uint8), 100 * (spots > 0).sum() / leaf_area


def test_healthy_leaf_scores_near_zero():
    img, _ = leaf_with_spots()
    sev = measure(img)
    assert sev.percent < 1.0 and sev.grade == "none"


def test_severity_tracks_true_spot_area():
    for n, r in [(10, 8), (25, 10), (40, 14)]:
        img, truth = leaf_with_spots(radius=r, n=n, seed=n)
        sev = measure(img)
        assert abs(sev.percent - truth) < 0.25 * truth + 1.0, (n, r, sev.percent, truth)


def test_severity_grows_with_damage():
    scores = [measure(leaf_with_spots(radius=10, n=n, seed=1)[0]).percent for n in (0, 10, 30)]
    assert scores[0] < scores[1] < scores[2]


def test_dark_lesions_count_as_leaf():
    img, _ = leaf_with_spots()
    cv2.circle(img, (200, 200), 25, (20, 20, 20), -1)   # black necrotic patch
    sev = measure(img)
    assert sev.leaf_mask[200, 200] == 255 and sev.lesion_mask[200, 200] == 255


def test_fill_holes_and_border_fraction():
    m = np.zeros((50, 50), np.uint8)
    cv2.rectangle(m, (10, 10), (40, 40), 255, -1)
    m[20:30, 20:30] = 0
    assert fill_holes(m)[25, 25] == 255
    assert border_fraction(m) == 0
    assert border_fraction(np.full((50, 50), 255, np.uint8)) == 1


def test_grades():
    assert [grade_of(x) for x in (0, 2, 5, 10, 20, 25, 60)] == \
        ["none", "none", "low", "low", "moderate", "moderate", "high"]


def test_advice_complete_and_sourced():
    assert set(ADVICE) == set(CLASSES)
    for c, a in ADVICE.items():
        assert a["en"] and a["ar"] and a["cause_en"] and a["cause_ar"]
        assert len(a["tips_en"]) == len(a["tips_ar"]) >= 2
        assert all(any("\u0600" <= ch <= "\u06ff" for ch in t) for t in a["tips_ar"]), c
        assert a["source"][1].startswith("https://")


def _probs(top, p_top, second, p_second):
    rest = (1 - p_top - p_second) / (len(CLASSES) - 2)
    probs = {c: rest for c in CLASSES}
    probs[top], probs[second] = p_top, p_second
    return probs


def test_report_notes_and_html():
    img, _ = leaf_with_spots(radius=12, n=30)
    sev = measure(img)
    r = build("leaf.jpg", _probs("early_blight", 0.9, "target_spot", 0.05), sev)
    assert r.label == "early_blight" and r.runner_up == "target_spot" and r.confident
    assert r.notes_en == [] and r.grade in ("moderate", "high")
    page = to_html(r, sev)
    assert 'dir="rtl"' in page and ADVICE["early_blight"]["ar"] in page
    assert "data:image/jpeg;base64," in page and ADVICE["early_blight"]["source"][1] in page

    unsure = build("x.jpg", _probs("late_blight", 0.35, "early_blight", 0.30), sev)
    assert not unsure.confident and len(unsure.notes_en) == len(unsure.notes_ar) == 1


def test_report_flags_inconsistent_results():
    clean, _ = leaf_with_spots()
    spotted, _ = leaf_with_spots(radius=12, n=40)
    a = build("a.jpg", _probs("septoria_leaf_spot", 0.8, "healthy", 0.1), measure(clean))
    assert any("does not fit" in n for n in a.notes_en)
    b = build("b.jpg", _probs("healthy", 0.8, "septoria_leaf_spot", 0.1), measure(spotted))
    assert any("discoloured" in n for n in b.notes_en)
    v = build("v.jpg", _probs("mosaic_virus", 0.8, "healthy", 0.1), measure(clean))
    assert any("under-counts" in n for n in v.notes_en)
