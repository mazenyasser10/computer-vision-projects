"""Face detection and cropping.

Two detectors are available:

* ``haar``  - OpenCV's bundled frontal-face Haar cascade. Classical, needs no download,
  but misses profile faces and fires on some textures.
* ``yunet`` - OpenCV's YuNet CNN detector (``cv2.FaceDetectorYN``). Much more robust.
  The ONNX file is downloaded once from the OpenCV model zoo on GitHub.

Both return boxes as ``(x, y, w, h, score)`` in pixel coordinates.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
DEFAULT_CACHE = Path.home() / ".cache" / "dfd"


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0
    landmarks: np.ndarray | None = None  # YuNet only: 5x2 (right eye, left eye, nose, mouth R, mouth L)

    @property
    def area(self) -> int:
        return self.w * self.h


class FaceDetector:
    """Wraps both detectors. If the YuNet model cannot be downloaded, falls back to Haar."""

    def __init__(self, kind: str = "haar", min_size: int = 40, score_threshold: float = 0.8,
                 yunet_path: str | Path | None = None):
        self.kind = kind
        self.min_size = min_size
        self.score_threshold = score_threshold
        if kind == "yunet":
            try:
                path = Path(yunet_path) if yunet_path else DEFAULT_CACHE / "face_detection_yunet_2023mar.onnx"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    print(f"downloading YuNet face detector to {path}")
                    tmp = path.with_suffix(".part")
                    urllib.request.urlretrieve(YUNET_URL, tmp)
                    tmp.rename(path)
                self._yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold)
                return
            except Exception as e:  # noqa: BLE001
                print(f"YuNet unavailable ({e}); falling back to the Haar cascade")
                self.kind = kind = "haar"
        if kind == "haar":
            if not hasattr(cv2, "CascadeClassifier"):
                raise RuntimeError("Haar cascades need opencv-contrib-python(-headless) on OpenCV 5; "
                                   "install it or use --detector yunet")
            cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(str(cascade))
            if self._haar.empty():
                raise RuntimeError(f"could not load Haar cascade from {cascade}")
        else:
            raise ValueError(f"unknown detector {kind!r} (use 'haar' or 'yunet')")

    def detect(self, bgr: np.ndarray) -> list[Box]:
        if self.kind == "haar":
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(self.min_size, self.min_size))
            boxes = [Box(int(x), int(y), int(w), int(h)) for x, y, w, h in rects]
        else:
            h, w = bgr.shape[:2]
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(bgr)
            boxes = []
            if faces is not None:
                for f in faces:
                    x, y, bw, bh = (int(round(v)) for v in f[:4])
                    if min(bw, bh) >= self.min_size:
                        boxes.append(Box(x, y, bw, bh, float(f[-1]), f[4:14].reshape(5, 2).copy()))
        return sorted(boxes, key=lambda b: b.area, reverse=True)


def crop_face(bgr: np.ndarray, box: Box, margin: float = 0.3, size: int = 224) -> np.ndarray:
    """Square crop around ``box`` enlarged by ``margin`` on each side, resized to ``size``.

    Blending artefacts of face swaps sit on the face boundary, so a margin that keeps
    some hair, ears and background is important.
    """
    H, W = bgr.shape[:2]
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    side = max(box.w, box.h) * (1 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = bgr[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def center_crop(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Fallback when no detector is used: central square of the frame."""
    H, W = bgr.shape[:2]
    s = min(H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    return cv2.resize(bgr[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)
