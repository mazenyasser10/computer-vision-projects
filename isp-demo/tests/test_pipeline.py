import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isp.pipeline import (DEMOSAIC_METHODS, PATTERNS, ISPParams, black_level_correct,  # noqa: E402
                          ccm_from_xyz2cam, cfa_masks, demosaic, estimate_wb_gray_world,
                          mosaic, run_pipeline, srgb_degamma, srgb_gamma, STAGE_NAMES)
from isp.samples import list_samples, load_sample  # noqa: E402
from isp.simulate import simulate_bayer  # noqa: E402


def smooth_image(h=64, w=96):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.dstack([xx / w, yy / h, 0.5 + 0.3 * np.sin(xx / 15)]).astype(np.float32)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_masks_partition_and_counts(pattern):
    m = cfa_masks((6, 8), pattern)
    total = m["R"].astype(int) + m["G"] + m["B"]
    assert (total == 1).all()
    assert m["G"].sum() == 2 * m["R"].sum() == 2 * m["B"].sum()


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", DEMOSAIC_METHODS)
def test_demosaic_recovers_smooth_image(pattern, method):
    img = smooth_image()
    out = demosaic(mosaic(img, pattern), pattern, method)
    inner = (slice(4, -4), slice(4, -4))
    err = np.abs(out[inner] - img[inner]).mean()
    limit = 0.05 if method == "nearest" else 0.02
    assert err < limit, (method, pattern, err)


def test_malvar_beats_bilinear_on_detail():
    from PIL import Image
    path = Path(__file__).resolve().parents[1] / "samples" / "astronaut.jpg"
    img = np.asarray(Image.open(path), np.float32) / 255.0
    raw = mosaic(img, "RGGB")
    e_bil = np.abs(demosaic(raw, "RGGB", "bilinear") - img)[4:-4, 4:-4].mean()
    e_mal = np.abs(demosaic(raw, "RGGB", "malvar") - img)[4:-4, 4:-4].mean()
    assert e_mal < e_bil


def test_black_level_maps_range():
    raw = np.array([[64, 1023, 4095]], np.uint16)
    out = black_level_correct(raw, 64, 4095)
    np.testing.assert_allclose(out, [[0.0, (1023 - 64) / 4031, 1.0]], rtol=1e-6)


def test_gamma_roundtrip():
    x = np.linspace(0, 1, 101)
    np.testing.assert_allclose(srgb_degamma(srgb_gamma(x)), x, atol=1e-6)


def test_gray_world_neutralises_cast():
    img = 0.9 * smooth_image() * np.array([0.5, 1.0, 0.7], np.float32)
    gains = estimate_wb_gray_world(img)
    balanced = (img * gains).reshape(-1, 3).mean(0)
    assert np.ptp(balanced) < 1e-3


def test_ccm_keeps_white_white():
    xyz2cam = np.array([[0.8828, -0.2406, -0.0694],
                        [-0.4874, 1.2603, 0.2541],
                        [-0.066, 0.1509, 0.7587]])
    ccm = ccm_from_xyz2cam(xyz2cam)
    np.testing.assert_allclose(ccm @ np.ones(3), np.ones(3), atol=1e-5)


def test_full_pipeline_on_noise_free_simulation_matches_reference():
    yy, xx = np.mgrid[0:96, 0:128]
    img = (np.dstack([xx * 2, yy * 2, 255 - xx]) % 256).astype(np.uint8)
    sim = simulate_bayer(img, shot_noise=0, read_noise=0, exposure=1.0)
    p = ISPParams(pattern=sim.pattern, black_level=sim.black_level,
                  white_level=sim.white_level, camera_wb=sim.camera_wb, ccm=sim.ccm)
    res = run_pipeline(sim.raw, p)
    assert list(res.stages) == list(STAGE_NAMES)
    err = np.abs(res.final - sim.reference_srgb)[4:-4, 4:-4].mean()
    assert err < 0.03


@pytest.mark.parametrize("name", list_samples())
def test_every_sample_runs(name):
    s = load_sample(name)
    p = ISPParams(pattern=s.pattern, black_level=s.black_level, white_level=s.white_level,
                  camera_wb=s.camera_wb, ccm=s.ccm, denoise=0.3, sharpen=0.5)
    out = run_pipeline(s.raw, p).final
    assert out.shape == s.reference.shape
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
