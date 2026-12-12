import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from courtview.calibrate import court_error_m, homography_from_points  # noqa: E402
from courtview.pipeline import calibrate  # noqa: E402
from courtview.render import apply_h  # noqa: E402
from courtview.synth import render_scene  # noqa: E402
from courtview.templates import get_template  # noqa: E402


def test_templates_sane():
    for name in ("basketball", "nba", "futsal"):
        t = get_template(name)
        pts = t.sample_points()
        assert pts[:, 0].min() >= -1e-6 and pts[:, 0].max() <= t.length + 1e-6
        assert pts[:, 1].min() >= -1e-6 and pts[:, 1].max() <= t.width + 1e-6


def test_manual_homography_roundtrip():
    t = get_template("basketball")
    img, H, players = render_scene(t, seed=3)
    corners_px = apply_h(H, t.corners())
    Hm = homography_from_points(t.corners(), corners_px)
    assert court_error_m(Hm, H, t, img.shape) < 1e-3


def test_auto_calibration_synthetic():
    t = get_template("basketball")
    img, H, players = render_scene(t, seed=1000)  # a scene known to be solvable
    view = calibrate(img, t)
    assert court_error_m(view.H, H, t, img.shape) < 0.5
