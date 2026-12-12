"""Parking bay definitions: loading, saving, masks and grid subdivision.

A bay file is JSON:

    {
      "image_size": [width, height],
      "bays": [{"id": "A1", "polygon": [[x, y], [x, y], [x, y], [x, y]]}, ...]
    }

Polygons are in the pixel coordinates of the (undistorted) camera frame.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Bay:
    id: str
    polygon: np.ndarray  # (N, 2) int32, N >= 3

    @property
    def centroid(self) -> tuple[int, int]:
        m = cv2.moments(self.polygon.astype(np.float32))
        if m["m00"] == 0:
            x, y = self.polygon.mean(axis=0)
            return int(x), int(y)
        return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])


def load_bays(path: str | Path) -> tuple[list[Bay], tuple[int, int] | None]:
    data = json.loads(Path(path).read_text())
    bays = [Bay(str(b["id"]), np.asarray(b["polygon"], dtype=np.int32)) for b in data["bays"]]
    size = tuple(data["image_size"]) if data.get("image_size") else None
    return bays, size


def save_bays(path: str | Path, bays: list[Bay], image_size: tuple[int, int] | None) -> None:
    data = {
        "image_size": list(image_size) if image_size else None,
        "bays": [{"id": b.id, "polygon": b.polygon.astype(int).tolist()} for b in bays],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2))


def scale_bays(bays: list[Bay], src_size: tuple[int, int], dst_size: tuple[int, int]) -> list[Bay]:
    """Rescale polygons if the frames are a different resolution from the one used to draw them."""
    sx, sy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    if abs(sx - 1) < 1e-9 and abs(sy - 1) < 1e-9:
        return bays
    return [Bay(b.id, np.round(b.polygon * [sx, sy]).astype(np.int32)) for b in bays]


def bay_masks(bays: list[Bay], frame_shape: tuple[int, ...], shrink: float = 0.0) -> list[np.ndarray]:
    """One boolean mask per bay. ``shrink`` (0..0.4) pulls each polygon toward its centroid so
    painted bay lines and neighbouring cars that overhang the line are ignored. A negative value
    grows the polygon instead."""
    h, w = frame_shape[:2]
    masks = []
    for b in bays:
        poly = b.polygon.astype(np.float32)
        if shrink != 0:
            c = poly.mean(axis=0)
            poly = c + (poly - c) * (1.0 - shrink)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        masks.append(m.astype(bool))
    return masks


def subdivide_row(corners: np.ndarray, n: int, prefix: str = "", start: int = 1) -> list[Bay]:
    """Split one row of bays into ``n`` equal bays.

    ``corners`` are the 4 outer corners of the whole row, ordered TL, TR, BR, BL (TL->TR runs
    along the row). The split is done in a rectified unit rectangle and mapped back through a
    homography, so it stays correct under perspective (bays further away come out narrower).
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    H = cv2.getPerspectiveTransform(unit, corners)
    bays = []
    for i in range(n):
        x0, x1 = i / n, (i + 1) / n
        quad = np.float32([[[x0, 0], [x1, 0], [x1, 1], [x0, 1]]])
        poly = cv2.perspectiveTransform(quad, H)[0]
        bays.append(Bay(f"{prefix}{start + i}", np.round(poly).astype(np.int32)))
    return bays
