"""End-to-end: photo -> corners -> homography -> ISP correction."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import draw_quad, find_quad
from .isp import ISPConfig, enhance
from .warp import rectify


@dataclass
class PipelineResult:
    ok: bool
    corners: np.ndarray | None
    method: str
    rectified: np.ndarray | None
    enhanced: np.ndarray | None
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def process(img: np.ndarray, corners: np.ndarray | None = None, isp: ISPConfig | None = None,
            out_long: int = 1000, inset: int = 4) -> PipelineResult:
    """Run the full pipeline. Pass `corners` (TL, TR, BR, BL) to skip detection (manual clicks)."""
    method = "manual"
    if corners is None:
        q = find_quad(img)
        if q is None:
            return PipelineResult(False, None, "none", None, None, {"input": img})
        corners, method = q.corners, q.method
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    rect = rectify(img, corners, out_long=out_long, inset=inset)
    res = enhance(rect, isp)
    stages = {"input": img, "detected": draw_quad(img, corners), "rectified": rect}
    stages.update({k: v for k, v in res.stages.items() if k != "input"})
    return PipelineResult(True, corners, method, rect, res.image, stages)


def contact_sheet(stages: dict[str, np.ndarray], height: int = 320) -> np.ndarray:
    """Put every stage side by side with a label, for the README / debugging."""
    tiles = []
    for name, im in stages.items():
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        s = height / im.shape[0]
        t = cv2.resize(im, (max(1, int(im.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 28, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    return cv2.hconcat(tiles)
