"""Offline smoke tests: python -m pytest tests -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from medscreen.data import list_split
from medscreen.metrics import binary_report, pick_threshold, stratified_report
from medscreen.model import build_model
from medscreen.occlusion import occlusion_map

ROOT = Path(__file__).resolve().parents[1]


def test_metrics_confusion_matrix():
    y = [0, 0, 1, 1, 1]
    p = [0.1, 0.6, 0.7, 0.4, 0.9]
    r = binary_report(y, p, 0.5)
    assert r["confusion_matrix"] == [[1, 1], [1, 2]]
    assert abs(r["recall_sensitivity"] - 2 / 3) < 1e-9
    assert abs(r["specificity"] - 0.5) < 1e-9
    assert abs(r["precision"] - 2 / 3) < 1e-9


def test_recall_threshold_reaches_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    t = pick_threshold(y, p, "recall", 0.95)
    assert binary_report(y, p, t)["recall_sensitivity"] >= 0.95


def test_stratified():
    s = stratified_report([0, 1, 1], [0.2, 0.8, 0.3], ["normal", "bacterial", "viral"], 0.5)
    assert s["normal"]["value"] == 1.0 and s["bacterial"]["value"] == 1.0 and s["viral"]["value"] == 0.0


def test_backbone_frozen_head_trainable():
    net = build_model("resnet18", pretrained=False)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("fc.") for n in trainable)


def test_occlusion_shape():
    net = build_model("resnet18", pretrained=False).eval()
    heat = occlusion_map(net, torch.randn(3, 64, 64), patch=16, stride=16)
    assert heat.shape == (64, 64)


def test_end_to_end(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, check=True)
    data, out = tmp_path / "syn", tmp_path / "run"
    run("scripts/make_synthetic_data.py", "--out", str(data), "--n-normal", "10", "--n-pneumonia", "20")
    subtypes = {s.subtype for s in list_split(data, "train")}
    assert subtypes == {"normal", "bacterial", "viral"}
    run("-m", "medscreen.train", "--data", str(data), "--out", str(out), "--no-pretrained",
        "--epochs", "1", "--img-size", "64", "--workers", "0")
    run("-m", "medscreen.evaluate", "--data", str(data), "--ckpt", str(out / "model.pt"), "--workers", "0")
    run("-m", "medscreen.predict", "--ckpt", str(out / "model.pt"), "samples/normal_01.jpg",
        "--out", str(out / "demo"), "--stride", "32")
    assert (out / "test_report.json").exists() and (out / "demo" / "normal_01_occlusion.png").exists()
