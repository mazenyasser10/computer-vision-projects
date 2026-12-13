"""A small, readable image signal processor (ISP).

Every stage is a plain NumPy/OpenCV function so it can be studied (and unit
tested) on its own. ``run_pipeline`` chains them and keeps every intermediate
image, which is what the Streamlit app steps through.

Conventions
-----------
* Bayer mosaics are 2-D arrays. The CFA pattern is given as a 4-letter string
  read row by row over the top-left 2x2 cell, e.g. ``"RGGB"``.
* After the black-level stage, all data is float32 in [0, 1] and *linear*
  (proportional to light) until the gamma stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
DEMOSAIC_METHODS = ("nearest", "bilinear", "malvar", "opencv-vng", "opencv-ea")
WB_METHODS = ("camera / metadata", "gray world", "white patch", "manual", "none")


# --------------------------------------------------------------------------
# CFA helpers
# --------------------------------------------------------------------------
def cfa_masks(shape: tuple[int, int], pattern: str = "RGGB") -> dict[str, np.ndarray]:
    """Boolean masks telling which mosaic pixels are R, G and B."""
    pattern = pattern.upper()
    if pattern not in PATTERNS:
        raise ValueError(f"unknown CFA pattern {pattern!r}")
    h, w = shape
    masks = {c: np.zeros((h, w), bool) for c in "RGB"}
    for i, c in enumerate(pattern):
        dy, dx = divmod(i, 2)
        masks[c][dy::2, dx::2] = True
    return masks


def mosaic(rgb: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """Sample an RGB image through a colour filter array (the forward model)."""
    masks = cfa_masks(rgb.shape[:2], pattern)
    out = np.zeros(rgb.shape[:2], rgb.dtype)
    for ch, c in enumerate("RGB"):
        out[masks[c]] = rgb[..., ch][masks[c]]
    return out


def visualize_cfa(raw: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """Colour each mosaic pixel by its filter so the Bayer pattern is visible."""
    masks = cfa_masks(raw.shape, pattern)
    out = np.zeros(raw.shape + (3,), np.float32)
    for ch, c in enumerate("RGB"):
        out[..., ch][masks[c]] = raw[masks[c]]
    return out


# --------------------------------------------------------------------------
# Stage 1: black level + normalisation
# --------------------------------------------------------------------------
def black_level_correct(raw: np.ndarray, black: float, white: float) -> np.ndarray:
    """Subtract the sensor's dark offset and scale so white maps to 1.0."""
    x = (raw.astype(np.float32) - black) / max(float(white) - black, 1e-6)
    return np.clip(x, 0.0, 1.0)


# --------------------------------------------------------------------------
# Stage 2: demosaicing
# --------------------------------------------------------------------------
def _conv(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(x, -1, k.astype(np.float32), borderType=cv2.BORDER_REFLECT)


def demosaic_nearest(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Copy each 2x2 cell's R, (first) G and B sample to all four pixels."""
    h, w = raw.shape
    out = np.zeros((h, w, 3), np.float32)
    seen = set()
    for i, c in enumerate(pattern.upper()):
        if c in seen:  # use the first green of the cell only
            continue
        seen.add(c)
        dy, dx = divmod(i, 2)
        plane = raw[dy::2, dx::2]
        up = np.repeat(np.repeat(plane, 2, 0), 2, 1)
        # odd-sized images: the shifted planes can come out one pixel short
        up = np.pad(up, ((0, max(0, h - up.shape[0])), (0, max(0, w - up.shape[1]))),
                    mode="edge")
        out[..., "RGB".index(c)] = up[:h, :w]
    return out


def demosaic_bilinear(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Classic bilinear interpolation of the three sparse colour planes."""
    m = cfa_masks(raw.shape, pattern)
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0
    r = _conv(raw * m["R"], k_rb)
    g = _conv(raw * m["G"], k_g)
    b = _conv(raw * m["B"], k_rb)
    return np.dstack([r, g, b]).astype(np.float32)


def demosaic_malvar(raw: np.ndarray, pattern: str) -> np.ndarray:
    """Malvar-He-Cutler (2004) gradient-corrected linear interpolation.

    Bilinear interpolation plus a Laplacian correction taken from the channel
    that *was* measured at each pixel. Much less colour fringing than bilinear
    for the same cost (5x5 linear filters).
    """
    raw = raw.astype(np.float32)
    m = cfa_masks(raw.shape, pattern)
    h, w = raw.shape
    rows = np.broadcast_to(np.arange(h)[:, None] % 2, (h, w))

    # Which row parity holds red / blue samples
    r_row = pattern.upper().index("R") // 2
    b_row = pattern.upper().index("B") // 2
    g_in_r_row = m["G"] & (rows == r_row)
    g_in_b_row = m["G"] & (rows == b_row)

    # Filters from the paper (scaled by 1/8)
    g_at_rb = np.array([[0, 0, -1, 0, 0],
                        [0, 0, 2, 0, 0],
                        [-1, 2, 4, 2, -1],
                        [0, 0, 2, 0, 0],
                        [0, 0, -1, 0, 0]]) / 8.0
    # R/B at a green pixel, the known colour lies along the row
    rb_at_g_row = np.array([[0, 0, 0.5, 0, 0],
                            [0, -1, 0, -1, 0],
                            [-1, 4, 5, 4, -1],
                            [0, -1, 0, -1, 0],
                            [0, 0, 0.5, 0, 0]]) / 8.0
    rb_at_g_col = rb_at_g_row.T
    # R at B (and B at R)
    rb_at_br = np.array([[0, 0, -1.5, 0, 0],
                         [0, 2, 0, 2, 0],
                         [-1.5, 0, 6, 0, -1.5],
                         [0, 2, 0, 2, 0],
                         [0, 0, -1.5, 0, 0]]) / 8.0

    f_g = _conv(raw, g_at_rb)
    f_row = _conv(raw, rb_at_g_row)
    f_col = _conv(raw, rb_at_g_col)
    f_diag = _conv(raw, rb_at_br)

    r = np.where(m["R"], raw, 0.0)
    g = np.where(m["G"], raw, f_g)
    b = np.where(m["B"], raw, 0.0)

    # Red: at green pixels in red rows the red neighbours are horizontal
    r = np.where(g_in_r_row, f_row, r)
    r = np.where(g_in_b_row, f_col, r)
    r = np.where(m["B"], f_diag, r)
    # Blue: mirror image of the above
    b = np.where(g_in_b_row, f_row, b)
    b = np.where(g_in_r_row, f_col, b)
    b = np.where(m["R"], f_diag, b)
    return np.clip(np.dstack([r, g, b]), 0.0, 1.0).astype(np.float32)


_OPENCV_CODES = {
    # OpenCV names Bayer patterns by the 2nd row's first two pixels, so the
    # constants look "shifted" compared with the usual RGGB naming.
    "vng": {"RGGB": cv2.COLOR_BayerBG2RGB_VNG, "BGGR": cv2.COLOR_BayerRG2RGB_VNG,
            "GRBG": cv2.COLOR_BayerGB2RGB_VNG, "GBRG": cv2.COLOR_BayerGR2RGB_VNG},
    "ea": {"RGGB": cv2.COLOR_BayerBG2RGB_EA, "BGGR": cv2.COLOR_BayerRG2RGB_EA,
           "GRBG": cv2.COLOR_BayerGB2RGB_EA, "GBRG": cv2.COLOR_BayerGR2RGB_EA},
}


def demosaic_opencv(raw: np.ndarray, pattern: str, variant: str) -> np.ndarray:
    """OpenCV's VNG / edge-aware demosaicers, for comparison (needs uint8/16)."""
    u16 = np.clip(raw * 65535.0, 0, 65535).astype(np.uint16)
    if variant == "vng":  # VNG only supports 8-bit input
        u8 = np.clip(raw * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, _OPENCV_CODES["vng"][pattern]).astype(np.float32) / 255.0
    return cv2.cvtColor(u16, _OPENCV_CODES["ea"][pattern]).astype(np.float32) / 65535.0


def demosaic(raw: np.ndarray, pattern: str = "RGGB", method: str = "malvar") -> np.ndarray:
    pattern = pattern.upper()
    if method == "nearest":
        return demosaic_nearest(raw, pattern)
    if method == "bilinear":
        return demosaic_bilinear(raw, pattern)
    if method == "malvar":
        return demosaic_malvar(raw, pattern)
    if method == "opencv-vng":
        return demosaic_opencv(raw, pattern, "vng")
    if method == "opencv-ea":
        return demosaic_opencv(raw, pattern, "ea")
    raise ValueError(f"unknown demosaic method {method!r}")


# --------------------------------------------------------------------------
# Stage 3: white balance
# --------------------------------------------------------------------------
def estimate_wb_gray_world(rgb: np.ndarray) -> np.ndarray:
    """Gray-world: assume the scene averages to neutral grey."""
    valid = rgb.max(axis=2) < 0.98  # ignore clipped pixels
    pix = rgb[valid] if valid.any() else rgb.reshape(-1, 3)
    mean = pix.mean(axis=0) + 1e-6
    return (mean[1] / mean).astype(np.float32)


def estimate_wb_white_patch(rgb: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """White-patch / max-RGB: assume the brightest (unclipped) pixels are white."""
    valid = rgb.max(axis=2) < 0.98
    pix = rgb[valid] if valid.any() else rgb.reshape(-1, 3)
    top = np.percentile(pix, percentile, axis=0) + 1e-6
    return (top[1] / top).astype(np.float32)


def white_balance(rgb: np.ndarray, gains) -> np.ndarray:
    g = np.asarray(gains, np.float32).reshape(1, 1, 3)
    return rgb * g  # no clipping yet: the CCM may bring values back in range


# --------------------------------------------------------------------------
# Stage 4: colour correction (camera RGB -> linear sRGB)
# --------------------------------------------------------------------------
def color_correct(rgb: np.ndarray, ccm) -> np.ndarray:
    ccm = np.asarray(ccm, np.float32)
    out = rgb.reshape(-1, 3) @ ccm.T
    return np.clip(out.reshape(rgb.shape), 0.0, 1.0)


def ccm_from_xyz2cam(xyz2cam: np.ndarray) -> np.ndarray:
    """Build a camera->sRGB matrix from a DNG/dcraw style XYZ->camera matrix."""
    srgb2xyz = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
    srgb2cam = np.asarray(xyz2cam, float)[:3, :3] @ srgb2xyz
    srgb2cam /= srgb2cam.sum(axis=1, keepdims=True)  # white stays white
    return np.linalg.inv(srgb2cam).astype(np.float32)


# --------------------------------------------------------------------------
# Stage 5: denoise (optional)
# --------------------------------------------------------------------------
def denoise(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Edge-preserving bilateral filter; ``strength`` 0 disables it."""
    if strength <= 0:
        return rgb
    sigma_color = 0.02 + 0.15 * strength
    return cv2.bilateralFilter(rgb.astype(np.float32), d=5,
                               sigmaColor=sigma_color, sigmaSpace=1.5 + 2 * strength)


# --------------------------------------------------------------------------
# Stage 6: exposure + tone / gamma
# --------------------------------------------------------------------------
def srgb_gamma(x: np.ndarray) -> np.ndarray:
    """The sRGB opto-electronic transfer function (linear -> display)."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_degamma(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def tone_map(rgb: np.ndarray, exposure_ev: float = 0.0, gamma: str = "sRGB",
             contrast: float = 0.0) -> np.ndarray:
    x = rgb * (2.0 ** exposure_ev)
    if gamma == "sRGB":
        y = srgb_gamma(x)
    elif gamma == "linear (none)":
        y = np.clip(x, 0, 1)
    else:  # plain power law, e.g. "2.2"
        y = np.power(np.clip(x, 0, 1), 1.0 / float(gamma))
    if contrast:
        # S-curve around mid-grey: blend with a smoothstep
        s = y * y * (3 - 2 * y)
        y = (1 - contrast) * y + contrast * s
    return np.clip(y, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# Stage 7: sharpening (optional)
# --------------------------------------------------------------------------
def sharpen(rgb: np.ndarray, amount: float, radius: float = 1.0) -> np.ndarray:
    """Unsharp mask."""
    if amount <= 0:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), radius)
    return np.clip(rgb + amount * (rgb - blur), 0.0, 1.0)


# --------------------------------------------------------------------------
# The full pipeline
# --------------------------------------------------------------------------
@dataclass
class ISPParams:
    pattern: str = "RGGB"
    black_level: float = 0.0
    white_level: float = 4095.0
    demosaic: str = "malvar"
    wb_method: str = "camera / metadata"
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)  # used by "manual"
    camera_wb: tuple[float, float, float] | None = None     # from metadata
    ccm: np.ndarray | None = None
    apply_ccm: bool = True
    denoise: float = 0.0
    exposure_ev: float = 0.0
    gamma: str = "sRGB"
    contrast: float = 0.0
    sharpen: float = 0.0


@dataclass
class ISPResult:
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict[str, str] = field(default_factory=dict)

    @property
    def final(self) -> np.ndarray:
        return list(self.stages.values())[-1]


STAGE_NAMES = (
    "0 Raw mosaic",
    "1 Black level",
    "2 Demosaic",
    "3 White balance",
    "4 Colour correction",
    "5 Denoise",
    "6 Tone / gamma",
    "7 Sharpen",
)


def resolve_wb_gains(rgb: np.ndarray, p: ISPParams) -> np.ndarray:
    if p.wb_method == "gray world":
        return estimate_wb_gray_world(rgb)
    if p.wb_method == "white patch":
        return estimate_wb_white_patch(rgb)
    if p.wb_method == "manual":
        return np.asarray(p.wb_gains, np.float32)
    if p.wb_method == "camera / metadata" and p.camera_wb is not None:
        return np.asarray(p.camera_wb, np.float32)
    return np.ones(3, np.float32)


def run_pipeline(raw: np.ndarray, p: ISPParams) -> ISPResult:
    res = ISPResult()
    res.stages[STAGE_NAMES[0]] = raw.astype(np.float32) / max(p.white_level, 1.0)

    x = black_level_correct(raw, p.black_level, p.white_level)
    res.stages[STAGE_NAMES[1]] = x

    rgb = demosaic(x, p.pattern, p.demosaic)
    res.stages[STAGE_NAMES[2]] = rgb

    gains = resolve_wb_gains(rgb, p)
    rgb = white_balance(rgb, gains)
    res.info["wb_gains"] = ", ".join(f"{g:.3f}" for g in gains)
    res.stages[STAGE_NAMES[3]] = rgb

    if p.apply_ccm and p.ccm is not None:
        rgb = color_correct(rgb, p.ccm)
    else:
        rgb = np.clip(rgb, 0.0, 1.0)
    res.stages[STAGE_NAMES[4]] = rgb

    rgb = denoise(rgb, p.denoise)
    res.stages[STAGE_NAMES[5]] = rgb

    rgb = tone_map(rgb, p.exposure_ev, p.gamma, p.contrast)
    res.stages[STAGE_NAMES[6]] = rgb

    rgb = sharpen(rgb, p.sharpen)
    res.stages[STAGE_NAMES[7]] = rgb
    return res


def is_linear_stage(name: str) -> bool:
    """Stages before tone mapping hold linear data (look dark on screen)."""
    return STAGE_NAMES.index(name) < STAGE_NAMES.index("6 Tone / gamma")
