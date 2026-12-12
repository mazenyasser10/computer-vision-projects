import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import make_scene, make_views  # noqa: E402
from panorama import stitch  # noqa: E402
from panorama.homography import dlt, project, ransac_homography  # noqa: E402


def random_h(rng):
    H = np.eye(3) + rng.normal(0, [[0.05, 0.05, 20], [0.05, 0.05, 20], [1e-4, 1e-4, 0]])
    return H / H[2, 2]


def test_dlt_exact():
    rng = np.random.default_rng(1)
    H = random_h(rng)
    src = rng.uniform(0, 500, (10, 2))
    assert np.allclose(dlt(src, project(H, src)), H, atol=1e-6)


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(2)
    H = random_h(rng)
    src = rng.uniform(0, 800, (200, 2))
    dst = project(H, src) + rng.normal(0, 0.5, (200, 2))
    out = rng.choice(200, 80, replace=False)
    dst[out] = rng.uniform(0, 800, (80, 2))
    Hest, inl = ransac_homography(src, dst, thresh=3.0)
    assert inl[np.setdiff1d(np.arange(200), out)].mean() > 0.95
    assert inl[out].mean() < 0.1
    assert np.abs(project(Hest, src) - project(H, src)).max() < 2.0


@pytest.fixture(scope="module")
def views():
    return make_views(make_scene(seed=3), n=5, overlap=0.4, seed=3)


@pytest.mark.parametrize("blender", ["multiband", "feather"])
def test_recovers_order_from_shuffled_input(views, blender):
    perm = [3, 0, 4, 1, 2]  # shuffled input order
    res = stitch([views[k] for k in perm], blender=blender)
    assert not res.dropped
    assert [perm[k] for k in res.order] == [0, 1, 2, 3, 4]
    h, w = views[0].shape[:2]
    assert res.panorama.shape[1] > 2.5 * w  # 5 views with 40% overlap ~ 3.4 widths
    assert res.valid.mean() > 0.8


def test_orb_also_works(views):
    res = stitch(views[:3], detector="orb", blender="feather")
    assert res.order == [0, 1, 2]


def test_unrelated_image_is_dropped(views):
    noise = np.random.default_rng(0).integers(0, 255, views[0].shape, dtype=np.uint8)
    res = stitch(views[:3] + [noise])
    assert res.dropped == [3]
