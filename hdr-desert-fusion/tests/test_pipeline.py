import numpy as np
import pytest

from hdr_fusion import align, crf, deghost, fusion, io, merge, metrics, synth, tonemap

TIMES = synth.DEFAULT_TIMES


@pytest.fixture(scope="module")
def scene():
    return synth.desert_radiance(h=240, w=360)


def _valid(gt):
    return metrics.luminance(gt) < 1000  # sun disk is clipped in every frame


def test_alignment_recovers_handheld_shift(scene):
    images, shifts = synth.render_bracket(scene, TIMES, max_shift=5, seed=3)
    _, offsets = align.align_bracket(images)
    # MTB is accurate to about a pixel; that is enough for the hat-weighted merge.
    for (ox, oy), (dx, dy) in zip(offsets, shifts):
        assert abs(ox + dx) <= 1 and abs(oy + dy) <= 1


def test_debevec_curve_matches_gamma_in_midtones(scene):
    images, _ = synth.render_bracket(scene, TIMES)
    g = crf.debevec_response(images, TIMES)
    assert np.all(np.diff(g, axis=0) >= 0)
    ref = crf.gamma_response()
    assert np.abs(g[60:200] - ref[60:200]).max() < 0.35


def test_merge_recovers_radiance(scene):
    images, _ = synth.render_bracket(scene, TIMES)
    g = crf.debevec_response(images, TIMES)
    hdr = merge.merge_radiance(images, TIMES, g)
    assert metrics.log_radiance_rmse(hdr, scene, _valid(scene)) < 0.05
    # Dynamic range far beyond 8 bits: shadow doorway vs sunlit facade.
    lum = metrics.luminance(hdr)
    assert lum.max() / max(np.percentile(lum, 1), 1e-9) > 500


def test_deghost_removes_walker(scene):
    images, _ = synth.render_bracket(scene, TIMES, moving_object=True)
    gt = synth.add_walker(scene, len(TIMES) // 2, len(TIMES))
    g = crf.debevec_response(images, TIMES)
    plain = merge.merge_radiance(images, TIMES, g)
    w, masks = deghost.ghost_weights(images, TIMES, g)
    clean = merge.merge_radiance(images, TIMES, g, w)
    e_plain = metrics.log_radiance_rmse(plain, gt, _valid(gt))
    e_clean = metrics.log_radiance_rmse(clean, gt, _valid(gt))
    assert e_clean < 0.5 * e_plain
    assert any(m.any() for m in masks)


def test_static_scene_has_no_ghosts(scene):
    images, _ = synth.render_bracket(scene, TIMES)
    g = crf.debevec_response(images, TIMES)
    _, masks = deghost.ghost_weights(images, TIMES, g)
    assert max(m.mean() for m in masks) < 0.01


def test_tonemaps_and_fusion_are_displayable(scene):
    images, _ = synth.render_bracket(scene, TIMES)
    hdr = merge.merge_radiance(images, TIMES, crf.gamma_response())
    outs = [op(hdr) for op in tonemap.OPERATORS.values()] + [fusion.exposure_fusion(images)]
    mid = images[len(images) // 2]
    for out in outs:
        assert out.dtype == np.uint8 and out.shape == mid.shape
        assert metrics.clipped_fraction(out)["white"] < metrics.clipped_fraction(mid)["white"]


def test_bracket_roundtrip(tmp_path, scene):
    images, _ = synth.render_bracket(scene, TIMES)
    io.save_bracket(tmp_path, images, TIMES)
    loaded, times, _ = io.load_bracket(tmp_path)
    assert np.allclose(times, TIMES)
    assert all(np.array_equal(a, b) for a, b in zip(loaded, images))


@pytest.mark.parametrize(
    "name,expected",
    [("dune_1-250.jpg", 1 / 250), ("dune_0.5s.png", 0.5), ("ev_1_8.jpg", 1 / 8)],
)
def test_exposure_from_filename(name, expected, tmp_path):
    assert io._filename_exposure(tmp_path / name) == pytest.approx(expected)
