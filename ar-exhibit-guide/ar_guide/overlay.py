"""Render the info overlay anchored to a marker.

Two styles, picked per marker per frame:

* ``plane``: an info card lying in the marker's plane, next to the marker,
  projected with the estimated pose. It looks "attached to the wall" and is
  the visually striking mode.
* ``billboard``: a screen-aligned tag pinned to the marker by a leader line.
  Used when the marker is small in the image or seen at a steep angle, where
  a projected card would be unreadable.

Text uses OpenCV's Hershey fonts, which are ASCII-only. Arabic text needs a
TTF renderer (e.g. Pillow + arabic-reshaper + python-bidi); see README.
"""

from __future__ import annotations

import textwrap

import cv2
import numpy as np

from .calibration import CameraModel
from .content import Exhibit
from .pose import MarkerPose

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


def render_card(ex: Exhibit, width_px: int = 560) -> np.ndarray:
    """Draw an info card as a BGRA image (alpha = card shape)."""
    pad, accent_w = 28, 12
    tw = width_px - 2 * pad - accent_w
    title_lines = _wrap(ex.title, FONT_BOLD, 1.05, 2, tw)
    body_lines = []
    for para in ex.body.split("\n"):
        body_lines += _wrap(para, FONT, 0.62, 1, tw) or [""]
    sub_lines = _wrap(ex.subtitle, FONT, 0.68, 1, tw) if ex.subtitle else []
    h = pad + 42 * len(title_lines) + 30 * len(sub_lines) + 12 + 27 * len(body_lines) + \
        (34 if ex.link else 0) + pad
    card = np.zeros((h, width_px, 4), np.uint8)
    card[..., :3] = (32, 28, 26)
    card[..., 3] = 225
    card[:, :accent_w, :3] = ex.accent
    card[:, :accent_w, 3] = 255
    _round_corners(card, 18)
    x, y = accent_w + pad, pad
    for line in title_lines:
        y += 36
        cv2.putText(card, line, (x, y), FONT_BOLD, 1.05, (255, 255, 255, 255), 2, cv2.LINE_AA)
        y += 6
    for line in sub_lines:
        y += 26
        cv2.putText(card, line, (x, y), FONT, 0.68, (*ex.accent, 255), 1, cv2.LINE_AA)
        y += 4
    y += 12
    cv2.line(card, (x, y - 4), (width_px - pad, y - 4), (90, 90, 90, 255), 1)
    for line in body_lines:
        y += 27
        cv2.putText(card, line, (x, y), FONT, 0.62, (225, 225, 225, 255), 1, cv2.LINE_AA)
    if ex.link:
        y += 34
        cv2.putText(card, ex.link, (x, y), FONT, 0.55, (180, 180, 180, 255), 1, cv2.LINE_AA)
    return card


def _wrap(text: str, font, scale, thick, max_w) -> list[str]:
    if not text:
        return []
    char_w = cv2.getTextSize("abcdefghij", font, scale, thick)[0][0] / 10
    return textwrap.wrap(text, max(8, int(max_w / char_w)))


def _round_corners(img: np.ndarray, r: int) -> None:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in [(r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)]:
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    img[..., 3] = (img[..., 3].astype(np.uint16) * mask // 255).astype(np.uint8)


def alpha_blit_warp(frame: np.ndarray, rgba: np.ndarray, dst_quad: np.ndarray) -> None:
    """Warp a BGRA image onto ``frame`` so its corners land on ``dst_quad``."""
    h, w = rgba.shape[:2]
    H_full = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst_quad.astype(np.float32))
    fh, fw = frame.shape[:2]
    x0, y0 = np.floor(dst_quad.min(0)).astype(int)
    x1, y1 = np.ceil(dst_quad.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 <= x0 or y1 <= y0:
        return
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(rgba, T @ H_full, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warped[..., 3:4].astype(np.float32) / 255
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + warped[..., :3] * a).astype(np.uint8)


class OverlayRenderer:
    def __init__(self, cam: CameraModel, card_scale: float = 2.8, min_marker_px: float = 45,
                 max_tilt_deg: float = 62, debug: bool = False):
        """``card_scale``: card width as a multiple of the marker width."""
        self.cam = cam
        self.card_scale = card_scale
        self.min_marker_px = min_marker_px
        self.max_tilt_deg = max_tilt_deg
        self.debug = debug
        self._cache: dict[str, np.ndarray] = {}

    def card(self, ex: Exhibit) -> np.ndarray:
        if ex.key not in self._cache:
            self._cache[ex.key] = render_card(ex)
        return self._cache[ex.key]

    def project(self, pts3d: np.ndarray, pose: MarkerPose) -> np.ndarray:
        p, _ = cv2.projectPoints(np.asarray(pts3d, np.float64), pose.rvec, pose.tvec,
                                 self.cam.K, self.cam.dist)
        return p.reshape(-1, 2)

    def style_for(self, pose: MarkerPose) -> str:
        if pose.apparent_size_px() < self.min_marker_px or pose.tilt_deg() > self.max_tilt_deg:
            return "billboard"
        return "plane"

    def draw(self, frame: np.ndarray, pose: MarkerPose, ex: Exhibit, style: str | None = None) -> str:
        style = style or self.style_for(pose)
        outline = self.project(self._marker_quad(pose), pose).astype(np.int32)
        color = tuple(int(c) for c in ex.accent)
        cv2.polylines(frame, [outline], True, color, 2 if not pose.predicted else 1, cv2.LINE_AA)
        if style == "plane" and self._draw_plane(frame, pose, ex):
            pass
        else:
            style = "billboard"
            self._draw_billboard(frame, pose, ex)
        if self.debug:
            L = min(pose.size_m)
            cv2.drawFrameAxes(frame, self.cam.K, self.cam.dist, pose.rvec, pose.tvec, L * 0.6, 2)
            c = outline.mean(0).astype(int)
            info = f"{pose.key} d={pose.distance_m:.2f}m tilt={pose.tilt_deg():.0f} err={pose.reproj_err:.2f}px"
            cv2.putText(frame, info, (c[0] - 120, c[1] + 40), FONT, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return style

    @staticmethod
    def _marker_quad(pose: MarkerPose) -> np.ndarray:
        w, h = pose.size_m[0] / 2, pose.size_m[1] / 2
        return np.array([[-w, h, 0], [w, h, 0], [w, -h, 0], [-w, -h, 0]])

    def _draw_plane(self, frame: np.ndarray, pose: MarkerPose, ex: Exhibit) -> bool:
        card = self.card(ex)
        ch, cw = card.shape[:2]
        mw, mh = pose.size_m
        W = self.card_scale * mw
        H = W * ch / cw
        gap = 0.15 * mw
        fh, fw = frame.shape[:2]
        # Try right of the marker first, then left, then above; keep the
        # first placement that stays mostly on screen.
        placements = [
            (mw / 2 + gap, mh / 2),                  # right, top-aligned
            (-mw / 2 - gap - W, mh / 2),             # left
            (-W / 2, mh / 2 + gap + H),              # above
        ]
        for x0, ytop in placements:
            quad3d = np.array([[x0, ytop, 0], [x0 + W, ytop, 0], [x0 + W, ytop - H, 0], [x0, ytop - H, 0]])
            # Cards in front of the camera only.
            R, _ = cv2.Rodrigues(pose.rvec)
            if np.any((quad3d @ R.T + pose.tvec)[:, 2] <= 0.05):
                continue
            q = self.project(quad3d, pose)
            inside = np.mean((q[:, 0] >= -0.1 * fw) & (q[:, 0] <= 1.1 * fw) &
                             (q[:, 1] >= -0.1 * fh) & (q[:, 1] <= 1.1 * fh))
            if inside >= 0.99 and cv2.isContourConvex(q.astype(np.float32)):
                alpha_blit_warp(frame, card, q)
                return True
        return False

    def _draw_billboard(self, frame: np.ndarray, pose: MarkerPose, ex: Exhibit) -> None:
        top = self.project(np.array([[0, pose.size_m[1] / 2, 0]]), pose)[0]
        label = ex.title if len(ex.title) <= 32 else ex.title[:30] + ".."
        (tw, th), _ = cv2.getTextSize(label, FONT_BOLD, 0.6, 1)
        fh, fw = frame.shape[:2]
        x = int(np.clip(top[0] - tw / 2 - 10, 4, fw - tw - 24))
        y = int(np.clip(top[1] - 40 - th, 4, fh - th - 20))
        tag = np.zeros((th + 18, tw + 20, 4), np.uint8)
        tag[..., :3] = (32, 28, 26)
        tag[..., 3] = 220
        tag[:, :5, :3] = ex.accent
        _round_corners(tag, 8)
        cv2.putText(tag, label, (12, th + 8), FONT_BOLD, 0.6, (255, 255, 255, 255), 1, cv2.LINE_AA)
        th2, tw2 = tag.shape[:2]
        quad = np.float32([[x, y], [x + tw2, y], [x + tw2, y + th2], [x, y + th2]])
        cv2.line(frame, (int(top[0]), int(top[1])), (x + tw2 // 2, y + th2), ex.accent, 2, cv2.LINE_AA)
        alpha_blit_warp(frame, tag, quad)
