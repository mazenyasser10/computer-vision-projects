"""ISP-style correction stage for harsh, uneven outdoor lighting.

Runs on the *rectified* card so every step only sees the card, not the background.
Stages, in the order a camera ISP would apply them:

  1. White balance      - remove the global colour cast (warm sun / blue shade).
  2. Shading correction - divide out a smooth illumination map so sunlit and shadowed
                          parts of the card end up at the same brightness ("flat-field").
  3. CLAHE              - local contrast enhancement on the L channel of Lab.
  4. (optional) Denoise / unsharp mask.

Every function takes and returns uint8 BGR.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


# ---------------------------------------------------------------- white balance
def gray_world(img: np.ndarray) -> np.ndarray:
    """Gray-world AWB: scale each channel so the channel means are equal."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def shades_of_gray(img: np.ndarray, p: float = 6.0) -> np.ndarray:
    """Shades-of-Gray AWB (Finlayson & Trezzi 2004): Minkowski p-norm of each channel.

    p=1 is gray-world, p=inf is white-patch; p around 6 is a robust middle ground.
    """
    f = img.astype(np.float32)
    norms = np.power(np.mean(np.power(f.reshape(-1, 3) / 255.0, p), axis=0), 1.0 / p)
    gains = norms.mean() / np.maximum(norms, 1e-6)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def white_patch(img: np.ndarray, pct: float = 99.0) -> np.ndarray:
    """White-patch / max-RGB AWB using a high percentile instead of the max (ignores specular spikes)."""
    f = img.astype(np.float32)
    ref = np.percentile(f.reshape(-1, 3), pct, axis=0)
    gains = ref.max() / np.maximum(ref, 1e-6)  # bring every channel's "white" up to the brightest one
    return np.clip(f * gains, 0, 255).astype(np.uint8)


WB_METHODS = {
    "none": lambda x: x,
    "gray_world": gray_world,
    "shades_of_gray": shades_of_gray,
    "white_patch": white_patch,
}


# ---------------------------------------------------------- shading correction
def illumination_map(channel: np.ndarray, text_px: int | None = None) -> np.ndarray:
    """Estimate the smooth illumination under dark print.

    A grey-scale morphological *closing* with a kernel larger than the text strokes
    removes the (dark) text and keeps the (bright) card background, including the
    sharp edge of a cast shadow. A light median blur then removes leftover texture.
    """
    h, w = channel.shape[:2]
    if text_px is None:
        text_px = max(15, int(round(min(h, w) / 18)))  # assumes strokes << 1/18 of short side
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (text_px | 1, text_px | 1))
    bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)
    bg = cv2.medianBlur(bg, (text_px // 2) | 1)
    return bg


def flatten_illumination(img: np.ndarray, mode: str = "lab", target: float | None = None,
                         text_px: int | None = None, max_gain: float = 4.0) -> np.ndarray:
    """Divide the image by its illumination map.

    mode="lab":         correct only the L channel (keeps the card's colours).
    mode="per_channel": correct B, G, R separately. This also performs *local* white
                        balance (sunlit areas are warm, shade is blue from skylight),
                        but assumes the card background is roughly neutral.
    max_gain caps how much a dark (shadowed) pixel is brightened, since the gain
    amplifies sensor noise by the same factor.
    """
    if mode == "lab":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        bg = illumination_map(lab[:, :, 0], text_px).astype(np.float32)
        t = target if target is not None else float(np.percentile(bg, 90))
        lab[:, :, 0] = np.clip(L * np.minimum(t / np.maximum(bg, 1.0), max_gain), 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if mode == "per_channel":
        out = np.empty_like(img)
        bgs = [illumination_map(img[:, :, c], text_px).astype(np.float32) for c in range(3)]
        t = target if target is not None else float(np.mean([np.percentile(b, 90) for b in bgs]))
        for c in range(3):
            out[:, :, c] = np.clip(img[:, :, c].astype(np.float32) * np.minimum(t / np.maximum(bgs[c], 1.0), max_gain), 0, 255)
        return out
    raise ValueError(f"unknown mode {mode!r}")


# ----------------------------------------------------------------------- CLAHE
def clahe_l(img: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on the Lab L channel."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[:, :, 0] = c.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, method: str = "bilateral") -> np.ndarray:
    if method == "bilateral":
        return cv2.bilateralFilter(img, 7, 30, 7)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
    raise ValueError(f"unknown denoise method {method!r}")


def unsharp(img: np.ndarray, sigma: float = 1.5, amount: float = 0.6) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def binarize(img: np.ndarray, block: int | None = None, C: int = 12) -> np.ndarray:
    """Adaptive-threshold 'scanned' look, handy as an OCR input."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if block is None:
        block = max(15, (min(gray.shape) // 12) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)


# -------------------------------------------------------------------- pipeline
@dataclass
class ISPConfig:
    wb: str = "shades_of_gray"   # none | gray_world | shades_of_gray | white_patch
    flatten: str | None = "lab"  # None | lab | per_channel
    # CLAHE is off by default: on both benchmarks it *lowered* OCR accuracy once shading
    # correction had already flattened the card (it re-amplifies noise in the formerly shadowed
    # part). It does help when shading correction is off. See the ablation in README.md.
    clahe: bool = False
    clahe_clip: float = 1.2
    clahe_tiles: int = 8
    denoise: str | None = "bilateral"  # None | bilateral | nlmeans
    sharpen: bool = False


@dataclass
class ISPResult:
    image: np.ndarray
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def enhance(img: np.ndarray, cfg: ISPConfig | None = None) -> ISPResult:
    cfg = cfg or ISPConfig()
    stages: dict[str, np.ndarray] = {"input": img}
    x = img
    if cfg.denoise:
        # Denoise *before* shading correction: the shading gain (up to 4x in deep shadow)
        # would otherwise amplify JPEG/sensor noise into speckles that OCR reads as text.
        x = denoise(x, cfg.denoise)
        stages["denoise"] = x
    if cfg.wb != "none":
        x = WB_METHODS[cfg.wb](x)
        stages["white_balance"] = x
    if cfg.flatten:
        x = flatten_illumination(x, mode=cfg.flatten)
        stages["shading"] = x
    if cfg.clahe:
        x = clahe_l(x, cfg.clahe_clip, cfg.clahe_tiles)
        stages["clahe"] = x
    if cfg.sharpen:
        x = unsharp(x)
        stages["sharpen"] = x
    return ISPResult(image=x, stages=stages)
