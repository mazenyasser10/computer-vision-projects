import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docscan import detect_corners, enhance, order_corners, rectify  # noqa: E402
from docscan.geometry import estimate_aspect, homography_dlt  # noqa: E402
from docscan.pdf_export import write_pdf  # noqa: E402
from docscan.synth import make_sample, random_quad  # noqa: E402


def test_order_corners_handles_any_input_order_and_45_degrees():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.allclose(order_corners(sq[perm]), sq)
    diamond = np.array([[50, 0], [100, 50], [50, 100], [0, 50]], np.float32)
    out = order_corners(diamond[[2, 0, 3, 1]])
    assert len({tuple(p) for p in out}) == 4  # no duplicates, still a valid cycle


def test_dlt_matches_opencv():
    rng = np.random.default_rng(0)
    for _ in range(20):
        src = rng.uniform(0, 1000, (4, 2)).astype(np.float32)
        dst = np.array([[0, 0], [400, 0], [400, 600], [0, 600]], np.float32)
        H1 = homography_dlt(src, dst)
        H2 = cv2.getPerspectiveTransform(src, dst)
        assert np.allclose(H1 / H1[2, 2], H2 / H2[2, 2], atol=1e-6, rtol=1e-5)


def test_aspect_estimate_recovers_true_ratio():
    rng = np.random.default_rng(1)
    for sw, sh in [(840, 1188), (856, 540)]:
        for _ in range(20):
            q = random_quad(rng, sw, sh, 1200, 900)
            r = estimate_aspect(q, (900, 1200))
            assert r is not None
            assert min(abs(r - sw / sh), abs(1 / r - sw / sh)) < 1e-3


@pytest.mark.parametrize("seed,kind", [(3, "page"), (4, "page"), (4, "id"), (7, "id"), (6, "page")])
def test_detect_and_rectify_synthetic(seed, kind):
    rng = np.random.default_rng(seed)
    img, flat, gt = make_sample(rng, kind)
    det = detect_corners(img, "auto")
    assert det.ok
    err = np.linalg.norm(det.corners - order_corners(gt), axis=1).max()
    assert err < 0.02 * np.hypot(*img.shape[:2])
    warped, _ = rectify(img, det.corners)
    r = warped.shape[1] / warped.shape[0]
    true = flat.shape[1] / flat.shape[0]
    assert abs(r - true) / true < 0.12  # aspect estimate is noise-sensitive, see README


def test_blank_image_returns_no_detection():
    assert not detect_corners(np.full((600, 800, 3), 127, np.uint8)).ok


def test_enhance_modes():
    rng = np.random.default_rng(2)
    _, flat, _ = make_sample(rng, "page")
    bw = enhance(flat, "bw")
    assert bw.ndim == 2 and set(np.unique(bw)) <= {0, 255}
    assert enhance(flat, "color").shape == flat.shape
    assert enhance(flat, "gray").ndim == 2


def test_pdf_export(tmp_path):
    pages = [np.full((300, 200), 255, np.uint8) for _ in range(2)]
    out = tmp_path / "x.pdf"
    write_pdf(pages, out, searchable=False)
    assert out.read_bytes()[:4] == b"%PDF"
