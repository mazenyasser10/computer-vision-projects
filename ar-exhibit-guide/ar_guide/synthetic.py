"""Synthetic test footage with ground-truth poses.

Until real campus footage exists, we render a virtual "exhibit wall" with
markers on it and fly a pinhole camera past it. Because we choose the camera
pose, we know the true marker pose in every frame, which lets us *measure*
pose accuracy (something real footage can't give you without a mocap rig).

World frame: the wall is the plane z = 0, x to the right, y up, z out of the
wall towards the visitor. Every marker is axis-aligned with the wall, so its
frame equals the world frame shifted to the marker centre.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import CameraModel, get_dictionary


@dataclass
class WallItem:
    key: str
    center: tuple[float, float]   # metres on the wall
    image: np.ndarray             # gray or BGR texture, full extent = size
    size_m: tuple[float, float]


@dataclass
class Wall:
    width_m: float = 4.4
    height_m: float = 2.0
    px_per_m: float = 1200.0
    items: list[WallItem] = field(default_factory=list)
    seed: int = 0

    def add_aruco(self, marker_id: int, center, length_m: float, dictionary: str) -> None:
        img = cv2.aruco.generateImageMarker(get_dictionary(dictionary), marker_id,
                                            int(length_m * self.px_per_m), borderBits=1)
        self.items.append(WallItem(str(marker_id), center, img, (length_m, length_m)))

    def add_image(self, key: str, center, image: np.ndarray, width_m: float) -> None:
        h, w = image.shape[:2]
        self.items.append(WallItem(key, center, image, (width_m, width_m * h / w)))

    def render_texture(self) -> np.ndarray:
        s = self.px_per_m
        W, H = int(self.width_m * s), int(self.height_m * s)
        rng = np.random.default_rng(self.seed)
        # Plaster-like wall: low-frequency shading + fine grain.
        low = cv2.resize(rng.normal(0, 1, (8, 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        grain = rng.normal(0, 4, (H, W)).astype(np.float32)
        base = np.clip(205 + 10 * low + grain, 0, 255)
        tex = cv2.merge([base * 0.95, base * 0.98, base]).astype(np.uint8)
        # Decor: a skirting board and some plain framed panels (clutter for the detector).
        cv2.rectangle(tex, (0, H - int(0.12 * s)), (W, H), (60, 70, 90), -1)
        for cx, cy, pw, ph in [(-1.55, 0.2, 0.5, 0.65), (-0.5, -0.05, 0.6, 0.45), (0.5, 0.3, 0.45, 0.6),
                               (1.6, 0.15, 0.55, 0.7)]:
            x, y = self._to_px((cx, cy))
            a, b = int(pw * s / 2), int(ph * s / 2)
            col = tuple(int(v) for v in rng.integers(40, 200, 3))
            cv2.rectangle(tex, (int(x) - a - 18, int(y) - b - 18), (int(x) + a + 18, int(y) + b + 18), (35, 45, 60), -1)
            cv2.rectangle(tex, (int(x) - a, int(y) - b), (int(x) + a, int(y) + b), col, -1)
            for _ in range(6):
                c2 = tuple(int(v) for v in rng.integers(0, 255, 3))
                p = (int(x + rng.uniform(-a, a) * 0.7), int(y + rng.uniform(-b, b) * 0.7))
                cv2.circle(tex, p, int(rng.uniform(0.1, 0.35) * min(a, b)), c2, -1, cv2.LINE_AA)
        for it in self.items:
            img = it.image if it.image.ndim == 3 else cv2.cvtColor(it.image, cv2.COLOR_GRAY2BGR)
            w, h = int(round(it.size_m[0] * s)), int(round(it.size_m[1] * s))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            x, y = self._to_px(it.center)
            x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
            q = int(0.2 * min(w, h))  # white quiet zone / paper around the item
            cv2.rectangle(tex, (x0 - q, y0 - q), (x0 + w + q, y0 + h + q), (245, 245, 245), -1)
            tex[y0:y0 + h, x0:x0 + w] = img
        return tex

    def _to_px(self, xy) -> tuple[float, float]:
        s = self.px_per_m
        return (xy[0] + self.width_m / 2) * s, (self.height_m / 2 - xy[1]) * s

    def canvas_to_world(self) -> np.ndarray:
        """3x3 map from texture pixel (u, v, 1) to wall-plane (x, y, 1)."""
        s = self.px_per_m
        return np.array([[1 / s, 0, -self.width_m / 2], [0, -1 / s, self.height_m / 2], [0, 0, 1]])


def look_at(cam_pos, target, up=(0, 1, 0)) -> tuple[np.ndarray, np.ndarray]:
    """World->camera (R, t) for an OpenCV camera at ``cam_pos`` looking at ``target``."""
    C = np.asarray(cam_pos, float)
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    down = -np.asarray(up, float)
    right = np.cross(down, f)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    return R, -R @ C


@dataclass
class GroundTruth:
    key: str
    rvec: np.ndarray
    tvec: np.ndarray
    corners: np.ndarray
    visible: bool


class WallRenderer:
    def __init__(self, wall: Wall, cam: CameraModel, supersample: int = 2):
        self.wall, self.cam, self.ss = wall, cam, supersample
        self.texture = wall.render_texture()

    def render(self, R: np.ndarray, t: np.ndarray, rng: np.random.Generator | None = None,
               blur_sigma: float = 0.6, noise_std: float = 3.0, gain: float = 1.0,
               motion_px: float = 0.0, jpeg_q: int | None = 85) -> tuple[np.ndarray, list[GroundTruth]]:
        w, h = self.cam.image_size
        ss = self.ss
        S = np.diag([ss, ss, 1.0])
        Hm = S @ self.cam.K @ np.column_stack([R[:, 0], R[:, 1], t]) @ self.wall.canvas_to_world()
        img = cv2.warpPerspective(self.texture, Hm, (w * ss, h * ss), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(70, 64, 60))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = self._degrade(img, rng or np.random.default_rng(0), blur_sigma, noise_std, gain, motion_px, jpeg_q)
        return img, self.ground_truth(R, t)

    def ground_truth(self, R, t) -> list[GroundTruth]:
        out = []
        rvec, _ = cv2.Rodrigues(R)
        w, h = self.cam.image_size
        for it in self.wall.items:
            c = np.array([*it.center, 0.0])
            tv = R @ c + t
            hw, hh = it.size_m[0] / 2, it.size_m[1] / 2
            quad = np.array([[-hw, hh, 0], [hw, hh, 0], [hw, -hh, 0], [-hw, -hh, 0]])
            cam_pts = (quad + c) @ R.T + t
            proj, _ = cv2.projectPoints(quad, rvec, tv, self.cam.K, self.cam.dist)
            proj = proj.reshape(4, 2)
            vis = bool(np.all(cam_pts[:, 2] > 0.05) and np.all(proj >= 0) and
                       np.all(proj[:, 0] < w) and np.all(proj[:, 1] < h))
            out.append(GroundTruth(it.key, rvec.ravel().copy(), tv, proj, vis))
        return out

    @staticmethod
    def _degrade(img, rng, blur_sigma, noise_std, gain, motion_px, jpeg_q):
        if motion_px >= 1:
            k = np.zeros((int(motion_px) * 2 + 1,) * 2, np.float32)
            k[k.shape[0] // 2, :] = 1
            M = cv2.getRotationMatrix2D((k.shape[1] / 2 - 0.5, k.shape[0] / 2 - 0.5), float(rng.uniform(0, 180)), 1)
            k = cv2.warpAffine(k, M, k.shape[::-1])
            img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
        if blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
        img = img.astype(np.float32) * gain + rng.normal(0, noise_std, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        if jpeg_q:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img


def default_camera(width=1280, height=720, hfov_deg=65.0) -> CameraModel:
    cam = CameraModel.from_fov(width, height, hfov_deg)
    cam.source = "synthetic"
    return cam


def demo_wall(dictionary="DICT_5X5_100", length_m=0.10, image_target: np.ndarray | None = None) -> Wall:
    """Three ArUco exhibits (ids 0-2) and optionally one picture target."""
    wall = Wall()
    # Each marker sits beside a framed "artwork", like a museum label.
    wall.add_aruco(0, (-1.1, -0.05), length_m, dictionary)
    wall.add_aruco(1, (-0.05, -0.38), length_m, dictionary)
    wall.add_aruco(2, (1.2, -0.1), length_m, dictionary)
    if image_target is not None:
        wall.add_image("poster", (0.55, -0.42), image_target, 0.30)
    return wall


def walkthrough_poses(n_frames: int = 180, seed: int = 0):
    """A visitor walking along the wall, drifting closer/further, looking around."""
    rng = np.random.default_rng(seed)
    for i in range(n_frames):
        s = i / max(n_frames - 1, 1)
        x = -1.5 + 3.0 * s
        z = 1.25 + 0.35 * np.sin(2 * np.pi * s * 1.5)
        y = 0.0 + 0.06 * np.sin(2 * np.pi * s * 3)
        target = (x + 0.25 * np.sin(2 * np.pi * s * 2), -0.2, 0.0)
        R, t = look_at((x, y, z), target)
        # Hand shake: tiny random roll/yaw.
        jitter, _ = cv2.Rodrigues(rng.normal(0, 0.004, 3))
        yield jitter @ R, jitter @ t


def charuco_views(board, cam: CameraModel, n: int = 20, seed: int = 0, px_per_m: float = 4000):
    """Render a ChArUco board at random poses (for testing calibration)."""
    rng = np.random.default_rng(seed)
    sx, sy = board.getChessboardSize()
    sq = board.getSquareLength()
    Wm, Hm = sx * sq, sy * sq
    tex = board.generateImage((int(Wm * px_per_m), int(Hm * px_per_m)), marginSize=0, borderBits=1)
    tex = cv2.copyMakeBorder(tex, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=255)
    # Texture px -> board coordinates (origin at board corner, y down, like getChessboardCorners).
    A = np.array([[1 / px_per_m, 0, -200 / px_per_m], [0, 1 / px_per_m, -200 / px_per_m], [0, 0, 1]])
    w, h = cam.image_size
    views = []
    for _ in range(n):
        rv = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3)])
        R, _ = cv2.Rodrigues(rv)
        z = rng.uniform(0.35, 0.6)
        centre = np.array([Wm / 2, Hm / 2, 0])
        offset = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), z])
        t = offset - R @ centre
        Hmat = cam.K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
        img = cv2.warpPerspective(tex, Hmat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=120)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        views.append(img)
    return views
