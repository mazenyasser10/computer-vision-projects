"""Smoke test of the transfer-learning script on a tiny generated dataset (no download)."""
import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")


def test_train_smoke(tmp_path):
    from junction_counter.classifier import CNNClassifier
    from junction_counter.train import main

    rng = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 2), ("test", 2)):
        for cls, col in (("bus", (0, 140, 255)), ("car", (200, 60, 60))):
            d = tmp_path / "data" / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                img = rng.integers(0, 60, (40, 60, 3)).astype(np.uint8)
                img[10:30, 10:50] = col
                cv2.imwrite(str(d / f"{i}.jpg"), img)
    out = tmp_path / "run"
    main(["--data", str(tmp_path / "data"), "--out", str(out), "--no-pretrained",
          "--epochs-head", "1", "--epochs-finetune", "1", "--img-size", "64", "--batch", "4"])
    m = json.loads((out / "metrics.json").read_text())
    assert m["classes"] == ["bus", "car"] and "test_acc" in m
    clf = CNNClassifier(out / "vehicle_classifier.pt", device="cpu")
    p = clf.predict([cv2.imread(str(tmp_path / "data" / "test" / "car" / "0.jpg"))])
    assert p.label in ("bus", "car") and abs(sum(p.probs.values()) - 1) < 1e-4
