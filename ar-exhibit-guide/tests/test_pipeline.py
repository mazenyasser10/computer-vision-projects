import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ar_guide.calibration import DEFAULT_BOARD, CameraModel, calibrate_charuco, make_charuco_board  # noqa: E402
from ar_guide.content import ExhibitCatalog  # noqa: E402
from ar_guide.markers import aruco_tile, mm_to_px, sample_image_target  # noqa: E402
from ar_guide.overlay import OverlayRenderer  # noqa: E402
from ar_guide.planar_target import PlanarTargetDetector  # noqa: E402
from ar_guide.pose import (MarkerPose, PoseEstimator, PoseTracker, resolve_coplanar,  # noqa: E402
                           rotation_angle_deg)
from ar_guide.synthetic import (Wall, WallRenderer, charuco_views, default_camera, demo_wall,  # noqa: E402
                                look_at)


@pytest.fixture(scope="module")
def cam():
    return default_camera()


@pytest.fixture(scope="module")
def renderer(cam):
    return WallRenderer(demo_wall(image_target=sample_image_target()), cam)


def test_aruco_pose_matches_ground_truth(cam, renderer):
    R, t = look_at((0.1, 0.0, 1.0), (-0.05, -0.3, 0))
    img, gt = renderer.render(R, t, np.random.default_rng(0))
    poses = {p.key: p for p in PoseEstimator(cam, "DICT_5X5_100", 0.10).detect(img)}
    g = next(g for g in gt if g.key == "1")
    assert g.visible and "1" in poses
    p = poses["1"]
    assert rotation_angle_deg(p.rvec, g.rvec) < 2.0
    assert np.linalg.norm(p.tvec - g.tvec) < 0.02


def test_image_target_homography_pose(cam, renderer):
    R, t = look_at((0.5, -0.3, 0.7), (0.55, -0.42, 0))
    img, gt = renderer.render(R, t, np.random.default_rng(1))
    det = PlanarTargetDetector(cam)
    det.add_target("poster", sample_image_target(), 0.30)
    poses = det.detect(img)
    g = next(g for g in gt if g.key == "poster")
    assert poses, "image target not found"
    assert np.linalg.norm(poses[0].tvec - g.tvec) < 0.03
    assert rotation_angle_deg(poses[0].rvec, g.rvec) < 4.0


def test_calibration_recovers_focal_length():
    truth = default_camera(960, 540, 60)
    board = make_charuco_board(**DEFAULT_BOARD)
    est = calibrate_charuco(charuco_views(board, truth, 15, seed=2), board)
    assert abs(est.K[0, 0] / truth.K[0, 0] - 1) < 0.02
    assert est.rms < 1.0


def test_camera_model_roundtrip_and_scaling(tmp_path):
    cam = CameraModel.from_fov(1280, 720)
    cam.save(tmp_path / "c.json")
    back = CameraModel.load(tmp_path / "c.json").scaled_to(640, 360)
    assert np.isclose(back.K[0, 0], cam.K[0, 0] / 2)
    with pytest.raises(ValueError):
        cam.scaled_to(640, 480)


def test_tracker_holds_and_smooths(cam):
    p = MarkerPose("3", np.zeros((4, 2)), np.array([0.0, 0, 0]), np.array([0, 0, 1.0]), (0.1, 0.1))
    q = MarkerPose("3", np.zeros((4, 2)), np.array([0.0, 0, 0]), np.array([0, 0, 1.2]), (0.1, 0.1))
    trk = PoseTracker(alpha=0.5, hold_frames=2)
    trk.update([p])
    out = trk.update([q])
    assert np.isclose(out[0].tvec[2], 1.1)
    assert trk.update([])[0].predicted
    trk.update([])
    assert trk.update([]) == []


def test_coplanar_consensus_fixes_flip():
    def pose(key, normal_ok):
        good, bad = np.array([0.0, 0, 0]), np.array([0.6, 0, 0])
        r, alt = (good, bad) if normal_ok else (bad, good)
        return MarkerPose(key, np.zeros((4, 2)), r, np.array([0, 0, 1.0]), (0.1, 0.1),
                          alternatives=[(alt, np.array([0, 0, 1.0]), 0.2)])
    fixed = resolve_coplanar([pose("a", True), pose("b", True), pose("c", False)])
    assert all(rotation_angle_deg(p.rvec, np.zeros(3)) < 1e-6 for p in fixed)


def test_overlay_draws_and_catalog(cam, renderer):
    cat = ExhibitCatalog.load(ROOT / "exhibits.json")
    R, t = look_at((-0.95, 0.0, 0.7), (-0.95, -0.05, 0))
    img, _ = renderer.render(R, t, np.random.default_rng(2))
    poses = PoseEstimator(cam, cat.dictionary, cat.marker_length).detect(img)
    assert poses
    out = img.copy()
    style = OverlayRenderer(cam).draw(out, poses[0], cat.get(poses[0].key))
    assert style == "plane"
    assert np.abs(out.astype(int) - img).sum() > 1e5
    assert cat.get("999").title == "Marker 999"


def test_printed_marker_size():
    tile = aruco_tile(0, "DICT_5X5_100", 0.10, dpi=300)
    side = mm_to_px(100, 300)
    gray = tile[: tile.shape[1], :]
    black = np.where(gray.min(0) < 50)[0]
    assert abs((black[-1] - black[0] + 1) - side) <= 2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    _, ids, _ = det.detectMarkers(tile)
    assert ids is not None and ids.ravel().tolist() == [0]
