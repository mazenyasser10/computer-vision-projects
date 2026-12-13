"""Load the demo inputs: simulated Bayer captures and one real camera RAW."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .simulate import simulate_bayer

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"

PHOTOS = {
    "Coffee cup (simulated Bayer)": "coffee.jpg",
    "Chelsea the cat (simulated Bayer)": "chelsea.jpg",
    "Astronaut Eileen Collins (simulated Bayer)": "astronaut.jpg",
    "Falcon 9 launch (simulated Bayer)": "rocket.jpg",
}
TEST_CHART = "Test chart: zone plate + colour bars (simulated Bayer)"
ISS_RAW = "ISS aurora (real Nikon D3S RAW)"


@dataclass
class Sample:
    name: str
    raw: np.ndarray
    pattern: str
    black_level: float
    white_level: float
    camera_wb: tuple[float, float, float]
    ccm: np.ndarray
    reference: np.ndarray | None  # sRGB float [0,1] to compare against
    reference_label: str
    simulated: bool


def list_samples() -> list[str]:
    names = list(PHOTOS) + [TEST_CHART]
    if (SAMPLES_DIR / "iss_aurora_bayer.png").exists():
        names.insert(0, ISS_RAW)
    return names


def make_test_chart(h: int = 384, w: int = 512) -> np.ndarray:
    """Zone plate (top) for aliasing / zipper artefacts + saturated colour bars."""
    yy, xx = np.mgrid[0:h // 2, 0:w].astype(np.float32)
    cy, cx = h / 4, w / 2
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    zone = 0.5 + 0.5 * np.cos(np.pi * r2 / (w * 0.9))
    top = np.dstack([zone] * 3)
    colors = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0],
                       [1, 0, 1], [1, 0, 0], [0, 0, 1], [0.2, 0.2, 0.2]], np.float32)
    bars = np.repeat(colors, int(np.ceil(w / len(colors))), axis=0)[:w]
    bottom = np.broadcast_to(bars[None], (h - h // 2, w, 3)).copy()
    # thin black diagonal lines over the bars show colour fringing on edges
    for k in range(0, w + h, 24):
        cv2.line(bottom, (k, 0), (k - h, h), (0, 0, 0), 1)
    return (np.vstack([top, bottom]) * 255).astype(np.uint8)


def load_sample(name: str, *, noise: float = 1.0, seed: int = 0) -> Sample:
    if name == ISS_RAW:
        meta = json.loads((SAMPLES_DIR / "iss_aurora.json").read_text())
        raw = cv2.imread(str(SAMPLES_DIR / "iss_aurora_bayer.png"), cv2.IMREAD_UNCHANGED)
        jpg = np.asarray(Image.open(SAMPLES_DIR / "iss_aurora_camera.jpg").convert("RGB"))
        return Sample(name, raw, meta["pattern"], meta["black_level"], meta["white_level"],
                      tuple(meta["camera_wb"]), np.array(meta["ccm"], np.float32),
                      jpg.astype(np.float32) / 255.0, "Camera's own JPEG (Nikon D3S)", False)

    if name == TEST_CHART:
        img = make_test_chart()
    else:
        img = np.asarray(Image.open(SAMPLES_DIR / PHOTOS[name]).convert("RGB"))
    sim = simulate_bayer(img, shot_noise=0.002 * noise, read_noise=0.0015 * noise, seed=seed)
    return Sample(name, sim.raw, sim.pattern, sim.black_level, sim.white_level,
                  sim.camera_wb, sim.ccm, sim.reference_srgb,
                  "Original photo (ground truth)", True)
