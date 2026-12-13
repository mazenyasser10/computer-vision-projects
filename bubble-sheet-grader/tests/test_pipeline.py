import json

import numpy as np
import pytest

from bubble_grader.grading import SheetResult, item_analysis, load_key, save_key
from bubble_grader.layout import SheetLayout
from bubble_grader.pipeline import grade_image
from bubble_grader.rectify import SheetNotFound, rectify
from bubble_grader.synth import fill_sheet, generate_dataset, photograph, simulate_class


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    # n=7 so that sheet 7 is photographed upside down.
    import bubble_grader.synth as synth
    orig = synth.simulate_class
    synth.simulate_class = lambda *a, **k: orig(*a, **{**k, "anomaly_rate": 0.03})
    try:
        generate_dataset(out, n=7, n_questions=40, seed=3, hard_fraction=0.5)
    finally:
        synth.simulate_class = orig
    return out


def test_reads_every_sheet_correctly(dataset):
    layout = SheetLayout()
    key = load_key(dataset / "answer_key.csv")
    n_multi = n_light = 0
    for img in sorted((dataset / "images").glob("*.jpg")):
        truth = json.loads((dataset / "truth" / f"{img.stem}.json").read_text())
        res, read = grade_image(img, key, layout)
        assert res.status != "failed", res.error
        assert res.student_id == truth["student_id"]
        for q, (ans, t, ef) in enumerate(zip(res.answers, truth["answers"], truth["expect_flag"])):
            flag = read.questions[q].flag
            if ef == "":
                assert ans == t and not flag, (img.name, q + 1, read.questions[q])
            elif ef == "multiple":
                n_multi += 1
                assert flag == "multiple", (img.name, q + 1)
            elif ef == "ambiguous":
                n_light += 1
                assert flag == "ambiguous", (img.name, q + 1)
            elif ef == "maybe":  # erased then re-marked: answer must still be right
                assert ans == t
    assert n_multi > 0 and n_light > 0  # the fixture really exercised the stretch goal


def test_upside_down_sheet_is_detected(dataset):
    from pathlib import Path

    import cv2
    res = rectify(cv2.imread(str(dataset / "images" / "sheet_007.jpg")), SheetLayout())
    assert res.rotation == 180


def test_non_sheet_fails_cleanly(tmp_path):
    import cv2
    blank = np.full((800, 600, 3), 200, np.uint8)
    with pytest.raises(SheetNotFound):
        rectify(blank, SheetLayout())
    p = tmp_path / "blank.jpg"
    cv2.imwrite(str(p), blank)
    res, read = grade_image(p, ["A"] * 5, SheetLayout())
    assert res.status == "failed" and read is None


def test_key_roundtrip_and_multi_answers(tmp_path):
    save_key(["A", "BD", "*"], tmp_path / "k.csv")
    assert load_key(tmp_path / "k.csv") == ["A", "BD", "*"]


def test_item_analysis():
    key = ["A", "B"]
    res = [SheetResult(str(i), "", [a, "B"], [a == "A", True], []) for i, a in
           enumerate(["A", "A", "A", "C", "C"])]
    rows = item_analysis(res, key, "ABCDE")
    assert rows[0]["facility"] == 0.6 and rows[0]["C"] == 2
    assert rows[1]["facility"] == 1.0 and "easy" in rows[1]["notes"]


def test_layout_validation():
    with pytest.raises(ValueError):
        SheetLayout(num_questions=100, questions_per_column=40).validate()


def test_inspect_handles_letters_inside_bubbles():
    """Template-free mode on a drawn sheet whose bubbles contain printed letters."""
    import cv2

    from bubble_grader.inspect_sheet import inspect
    img = np.full((900, 700), 245, np.uint8)
    filled = {(0, 1), (1, 4), (2, 0), (3, 2), (4, 1)}
    for q in range(5):
        for c in range(5):
            x, y = 150 + c * 90, 150 + q * 130
            cv2.circle(img, (x, y), 28, 30, 3, cv2.LINE_AA)
            cv2.putText(img, "ABCDE"[c], (x - 12, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 60, 2)
            if (q, c) in filled:
                cv2.circle(img, (x, y), 24, 35, -1, cv2.LINE_AA)
    ins = inspect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert len(ins.centers) == 25
    assert ins.counts["filled"] == 5
