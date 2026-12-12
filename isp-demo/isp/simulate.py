"""Turn an ordinary sRGB photo into a simulated Bayer RAW capture.

This runs the ISP *backwards* (an "unprocessing" model, similar in spirit to
Brooks et al., "Unprocessing Images for Learned Raw Denoising", CVPR 2019):

    sRGB  -> undo gamma -> linear sRGB -> into camera colour space (inverse CCM)
          -> undo white balance (apply the scene illuminant) -> exposure
          -> CFA sampling -> shot + read noise -> black level -> 12-bit ADC

Because we know every parameter we used, the app can show the "camera
metadata" white balance and CCM exactly, and the original photo is a ground
truth to measure the rebuilt image against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pipeline import mosaic, srgb_degamma

# A plausible camera colour matrix (camera RGB -> linear sRGB). Rows sum to 1
# so neutrals stay neutral. Values are in the range typical for DSLR sensors.
# GUESS: illustrative numbers, not measured from a real camera.
DEFAULT_CCM = np.array([[1.80, -0.62, -0.18],
                        [-0.22, 1.55, -0.33],
                        [0.04, -0.58, 1.54]], np.float32)

# Illuminant tint the sensor "sees" (R, G, B multipliers). Roughly a warm
# tungsten-ish light on a sensor with weak red / blue response.
DEFAULT_ILLUMINANT = (0.48, 1.0, 0.62)


@dataclass
class SimulatedRaw:
    raw: np.ndarray            # uint16 Bayer mosaic
    pattern: str
    black_level: int
    white_level: int
    camera_wb: tuple[float, float, float]
    ccm: np.ndarray
    reference_srgb: np.ndarray  # the input photo, float [0,1], for comparison


def simulate_bayer(srgb_u8: np.ndarray, *, pattern: str = "RGGB",
                   black_level: int = 256, bits: int = 12,
                   illuminant=DEFAULT_ILLUMINANT, ccm: np.ndarray = DEFAULT_CCM,
                   exposure: float = 0.9, shot_noise: float = 0.002,
                   read_noise: float = 0.0015, seed: int | None = 0) -> SimulatedRaw:
    rng = np.random.default_rng(seed)
    srgb = srgb_u8.astype(np.float32) / 255.0
    lin = srgb_degamma(srgb)

    cam = lin.reshape(-1, 3) @ np.linalg.inv(ccm).T     # sRGB -> camera RGB
    cam = cam.reshape(lin.shape) * np.asarray(illuminant, np.float32)
    cam = np.clip(cam * exposure, 0.0, 1.0)

    bayer = mosaic(cam, pattern)
    # Heteroscedastic Gaussian approximation of Poisson shot + read noise
    var = shot_noise * bayer + read_noise ** 2
    bayer = bayer + rng.normal(size=bayer.shape).astype(np.float32) * np.sqrt(var)

    white = 2 ** bits - 1
    adc = np.round(black_level + np.clip(bayer, 0, 1) * (white - black_level))
    raw = np.clip(adc, 0, white).astype(np.uint16)

    wb = tuple(float(illuminant[1] / v) for v in illuminant)
    return SimulatedRaw(raw, pattern, black_level, white, wb, ccm.copy(), srgb)
