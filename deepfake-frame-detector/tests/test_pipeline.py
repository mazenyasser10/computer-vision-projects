"""Offline end-to-end smoke tests on synthetic data (no downloads, CPU, ~1 min)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dfd.faces import Box, crop_face  # noqa: E402
from dfd.manifest import read_manifest  # noqa: E402
from dfd.metrics import aggregate_videos, frame_metrics, video_metrics  # noqa: E402
from dfd.swap import swap_face  # noqa: E402


def _frame(rng, fake: bool, size=96):
    """A smooth 'face' blob; fakes get a high-frequency checker patch (a learnable artefact)."""
    img = np.full((size, size, 3), rng.integers(60, 200), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 8), 0, 0, 360,
                tuple(int(c) for c in rng.integers(120, 230, 3)), -1)
    if fake:
        yy, xx = np.mgrid[0:24, 0:24]
        patch = ((yy // 2 + xx // 2) % 2 * 80).astype(np.uint8)[..., None]
        y0, x0 = size // 2 - 12, size // 2 - 12
        img[y0:y0 + 24, x0:x0 + 24] = np.clip(img[y0:y0 + 24, x0:x0 + 24].astype(int) + patch, 0, 255)
    return img


def _write_video(path: Path, frames):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


@pytest.fixture(scope="module")
def raw_videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for label, name in ((0, "real"), (1, "fake")):
        (root / name).mkdir()
        for v in range(10):
            _write_video(root / name / f"{name}{v:02d}.avi", [_frame(rng, bool(label)) for _ in range(6)])
    return root


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_end_to_end(raw_videos, tmp_path):
    data = tmp_path / "crops"
    run("scripts/prepare_data.py", "videos", "--root", raw_videos, "--out", data, "--detector", "none",
        "--frames", "4", "--size", "64", "--val", "0.2", "--test", "0.2")
    rows = read_manifest(data / "manifest.csv")
    assert {r.split for r in rows} == {"train", "val", "test"}
    for s in ("train", "val", "test"):  # stratified: both classes in every split
        assert {r.label for r in rows if r.split == s} == {0, 1}
    # a video never spans two splits
    split_of = {}
    for r in rows:
        assert split_of.setdefault(r.group, r.split) == r.split

    run_dir = tmp_path / "run"
    run("train.py", "--manifest", data / "manifest.csv", "--out", run_dir, "--backbone", "resnet18",
        "--no-pretrained", "--size", "64", "--epochs", "3", "--warmup", "0", "--batch-size", "8",
        "--lr", "1e-3", "--backbone-lr", "1e-3", "--workers", "0", "--device", "cpu")
    assert (run_dir / "best.pt").exists()

    run("evaluate.py", "--ckpt", run_dir / "best.pt", "--manifest", data / "manifest.csv",
        "--split", "test", "--workers", "0", "--device", "cpu")
    m = json.loads((run_dir / "eval_test" / "metrics.json").read_text())
    assert m["frame"]["n"] > 0 and m["video"]["n"] > 0
    assert (run_dir / "eval_test" / "per_video.csv").exists()

    quiz = tmp_path / "quiz.html"
    out = run("scripts/make_quiz.py", "--ckpt", run_dir / "best.pt", "--manifest", data / "manifest.csv",
              "--split", "test", "--n", "4", "--hard", "0.5", "--tile", "64", "--out", quiz)
    html = quiz.read_text()
    deck = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert len(deck["cards"]) == 4 and sum(c["label"] for c in deck["cards"]) == 2
    assert all(c["img"].startswith("data:image/jpeg;base64,") and 0 <= c["p"] <= 1 for c in deck["cards"])
    assert "__TITLE__" not in html and "model gets" in out

    video = next((raw_videos / "fake").glob("*.avi"))
    vis = tmp_path / "vis"
    out = run("predict.py", "--ckpt", run_dir / "best.pt", "--input", video, "--detector", "none",
              "--frames", "4", "--explain", "gradcam", "--save-vis", vis, "--device", "cpu")
    assert '"verdict"' in out
    res = json.loads((vis / "result.json").read_text())
    assert res["frames_with_face"] == 4 and len(list(vis.glob("f*.png"))) == 4

    img = vis / "f00000.png"
    run("predict.py", "--ckpt", run_dir / "best.pt", "--input", img, "--detector", "none",
        "--explain", "occlusion", "--device", "cpu")


def test_openforensics_layout(tmp_path):
    rng = np.random.default_rng(1)
    root, out = tmp_path / "of", tmp_path / "of_out"
    (root / "Val").mkdir(parents=True)
    coco = {"categories": [{"id": 0, "name": "Real"}, {"id": 1, "name": "Fake"}], "images": [], "annotations": []}
    for i in range(3):
        img = np.concatenate([_frame(rng, False), _frame(rng, True)], axis=1)
        cv2.imwrite(str(root / "Val" / f"{i}.jpg"), img)
        coco["images"].append({"id": i, "file_name": f"Val/{i}.jpg"})
        coco["annotations"] += [{"id": 2 * i, "image_id": i, "bbox": [20, 10, 56, 76], "category_id": 0},
                                {"id": 2 * i + 1, "image_id": i, "bbox": [116, 10, 56, 76], "category_id": 1}]
    (root / "Val_poly.json").write_text(json.dumps(coco))
    run("scripts/prepare_data.py", "openforensics", "--root", root, "--out", out, "--size", "64")
    rows = read_manifest(out / "manifest.csv")
    assert len(rows) == 6 and sum(r.label for r in rows) == 3 and {r.split for r in rows} == {"val"}


def test_crop_face_pads_at_border():
    img = np.zeros((100, 100, 3), np.uint8)
    crop = crop_face(img, Box(-10, -10, 40, 40), margin=0.5, size=64)
    assert crop.shape == (64, 64, 3)


def test_swap_face_changes_only_face_region():
    rng = np.random.default_rng(2)
    dst = _frame(rng, False, 160)
    src = np.full_like(dst, 30)
    cv2.circle(src, (80, 80), 40, (0, 0, 255), -1)
    out = swap_face(src, Box(40, 40, 80, 80), dst, Box(40, 40, 80, 80))
    assert out.shape == dst.shape
    diff = np.abs(out.astype(int) - dst.astype(int)).sum(-1)
    assert diff[60:100, 60:100].mean() > diff[:10, :10].mean()


def test_video_vote():
    videos = aggregate_videos(["a"] * 3 + ["b"] * 3, [1] * 3 + [0] * 3, [0.9, 0.8, 0.1, 0.2, 0.3, 0.7])
    assert videos["a"]["vote"] == 1 and videos["b"]["vote"] == 0
    tie = aggregate_videos(["c"] * 2, [1, 1], [0.9, 0.4])
    assert tie["c"]["vote"] == 1  # tie broken by mean prob 0.65
    vm = video_metrics(videos)
    assert vm["majority_vote_accuracy"] == 1.0
    fm = frame_metrics([1, 1, 1, 0, 0, 0], [0.9, 0.8, 0.1, 0.2, 0.3, 0.7])
    assert fm["confusion"] == [[2, 1], [1, 2]]


def test_commons_license_filter(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import fetch_samples

    def page(title, lic, mime="image/jpeg"):
        return {"title": title, "imageinfo": [{
            "url": f"https://upload.example/{title}", "thumburl": f"https://upload.example/800px-{title}",
            "descriptionurl": f"https://commons.example/{title}", "mime": mime,
            "extmetadata": {"LicenseShortName": {"value": lic}, "Artist": {"value": "<a>Someone</a>"}}}]}

    fake = {"query": {"pages": [page("a.jpg", "Public domain"), page("b.jpg", "CC BY-SA 4.0"),
                                page("c.jpg", "CC BY-NC 2.0"), page("d.jpg", "Fair use"),
                                page("e.svg", "CC0", "image/svg+xml"), page("f.jpg", "CC0")]}}
    monkeypatch.setattr(fetch_samples, "api", lambda params, ua: fake)
    got = fetch_samples.search_files("x", 10, "ua")
    assert [g["title"] for g in got] == ["a.jpg", "b.jpg", "f.jpg"]
    assert got[0]["author"] == "Someone" and got[0]["url"].startswith("https://upload.example/800px-")


def test_quiz_deck_takes_hardest_faces():
    sys.path.insert(0, str(ROOT / "scripts"))
    import random

    import make_quiz

    labels = np.array([0] * 6 + [1] * 6)
    #               real: one wrong (0.9), one unsure (0.45)       fake: one wrong (0.1)
    probs = np.array([0.9, 0.45, 0.1, 0.05, 0.02, 0.01, 0.1, 0.99, 0.98, 0.97, 0.96, 0.6])
    deck = make_quiz.pick_deck(labels, probs, 4, 0.5, random.Random(0))
    assert sorted(labels[deck].tolist()) == [0, 0, 1, 1]
    assert 0 in deck and 6 in deck  # the faces the model gets wrong come first
    full = make_quiz.pick_deck(labels, probs, 4, 1.0, random.Random(0))
    assert set(full) == {0, 1, 6, 11}
