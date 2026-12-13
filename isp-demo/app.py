"""Build-Your-Own-ISP: an interactive tour of a camera image pipeline.

    streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from isp.pipeline import (DEMOSAIC_METHODS, PATTERNS, STAGE_NAMES, WB_METHODS,
                          ISPParams, demosaic, is_linear_stage, run_pipeline,
                          srgb_gamma, visualize_cfa, black_level_correct,
                          color_correct)
from isp.samples import list_samples, load_sample

st.set_page_config(page_title="Build-Your-Own ISP", layout="wide")

STAGE_NOTES = {
    "0 Raw mosaic": "What the sensor delivers: one number per pixel, each behind a red, green "
                    "or blue filter (the Bayer colour filter array). Values still include the "
                    "black-level offset and are linear in light.",
    "1 Black level": "Subtract the dark offset the sensor adds even with no light, then divide "
                     "by (white - black) so the data runs from 0 to 1. Set the black level too "
                     "low and shadows turn milky; too high and they clip to black.",
    "2 Demosaic": "Fill in the two missing colours at every pixel by interpolating from the "
                  "neighbours. Cheap methods leave zipper edges and false colour on fine "
                  "detail; try the test chart and the 4x zoom.",
    "3 White balance": "Scale R, G and B so that a neutral object comes out neutral under the "
                       "scene's light. Camera metadata, gray-world and white-patch are three "
                       "ways to pick the gains.",
    "4 Colour correction": "A 3x3 matrix maps the sensor's own RGB (which overlaps a lot) to "
                           "standard linear sRGB. Turning it off gives the washed-out look of a "
                           "raw file.",
    "5 Denoise": "An edge-preserving bilateral filter. Raise the noise slider on a simulated "
                 "sample to see why this step exists.",
    "6 Tone / gamma": "Exposure, then the sRGB transfer curve so the linear data looks right "
                      "on a display, with an optional S-curve for contrast.",
    "7 Sharpen": "Unsharp masking restores some of the crispness lost to demosaicing and "
                 "denoising. Too much creates halos.",
}


# --------------------------------------------------------------------------
# Cached computation
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_sample(name: str, noise: float, seed: int):
    return load_sample(name, noise=noise, seed=seed)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_pipeline(name: str, noise: float, seed: int, params: dict):
    s = cached_sample(name, noise, seed)
    p = ISPParams(**params)
    return run_pipeline(s.raw, p)


def to_display(img: np.ndarray, stage: str, boost: bool, pattern: str, cfa_colors: bool):
    if img.ndim == 2:
        if cfa_colors:
            img = visualize_cfa(img, pattern)
    if boost and is_linear_stage(stage):
        img = srgb_gamma(img / max(np.percentile(img, 99.5), 1e-6))
    return np.clip(img, 0, 1)


def zoom(img: np.ndarray, cx: float, cy: float, size: int = 96, scale: int = 4):
    h, w = img.shape[:2]
    size = min(size, h, w)
    x0 = int(np.clip(cx * w - size / 2, 0, w - size))
    y0 = int(np.clip(cy * h - size / 2, 0, h - size))
    crop = img[y0:y0 + size, x0:x0 + size]
    return np.repeat(np.repeat(crop, scale, 0), scale, 1)


# --------------------------------------------------------------------------
# Sidebar: input + ISP parameters
# --------------------------------------------------------------------------
st.sidebar.title("Build-Your-Own ISP")
sample_name = st.sidebar.selectbox("Input", list_samples())
noise, seed = 1.0, 0
base = cached_sample(sample_name, 1.0, 0)
if base.simulated:
    noise = st.sidebar.slider("Sensor noise (x default)", 0.0, 10.0, 1.0, 0.5,
                              help="Shot + read noise added by the Bayer simulator")
    seed = st.sidebar.number_input("Noise seed", 0, 9999, 0)
sample = cached_sample(sample_name, noise, int(seed))

st.sidebar.header("1. Black level")
bl_default = float(sample.black_level)
black = st.sidebar.slider("Black level (DN)", 0.0, 1024.0, bl_default, 4.0,
                          help=f"From the file: {bl_default:.0f}")
white = st.sidebar.number_input("White level (DN)", 1.0, 65535.0, float(sample.white_level))

st.sidebar.header("2. Demosaic")
pattern = st.sidebar.selectbox("CFA pattern", PATTERNS, index=PATTERNS.index(sample.pattern),
                               help=f"Correct for this input: {sample.pattern}. Pick a wrong "
                                    "one to see what a mismatched pattern does.")
dm = st.sidebar.selectbox("Method", DEMOSAIC_METHODS, index=DEMOSAIC_METHODS.index("malvar"))

st.sidebar.header("3. White balance")
wb_method = st.sidebar.selectbox("Method", WB_METHODS, key="wb")
gains = (1.0, 1.0, 1.0)
if wb_method == "manual":
    gains = (st.sidebar.slider("R gain", 0.25, 4.0, float(sample.camera_wb[0]), 0.05),
             1.0,
             st.sidebar.slider("B gain", 0.25, 4.0, float(sample.camera_wb[2]), 0.05))

st.sidebar.header("4. Colour correction")
apply_ccm = st.sidebar.checkbox("Apply camera -> sRGB matrix", True)

st.sidebar.header("5-7. Finishing")
den = st.sidebar.slider("Denoise strength", 0.0, 1.0, 0.0, 0.05)
ev_default = 0.0 if sample.simulated else 1.5  # GUESS: the night aurora RAW needs a push
ev = st.sidebar.slider("Exposure (EV)", -3.0, 4.0, ev_default, 0.1)
gamma = st.sidebar.selectbox("Transfer curve", ("sRGB", "2.2", "1.8", "linear (none)"))
contrast = st.sidebar.slider("Contrast (S-curve)", 0.0, 1.0, 0.0, 0.05)
sharp = st.sidebar.slider("Sharpen amount", 0.0, 2.0, 0.0, 0.1)

params = dict(pattern=pattern, black_level=black, white_level=white, demosaic=dm,
              wb_method=wb_method, wb_gains=gains, camera_wb=tuple(sample.camera_wb),
              ccm=sample.ccm, apply_ccm=apply_ccm, denoise=den, exposure_ev=ev,
              gamma=gamma, contrast=contrast, sharpen=sharp)
result = cached_pipeline(sample_name, noise, int(seed), params)

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("Build-Your-Own ISP")
st.caption(f"{sample_name} · {sample.raw.shape[1]}x{sample.raw.shape[0]} Bayer {sample.pattern}, "
           f"black {sample.black_level:.0f}, white {sample.white_level:.0f} · "
           f"WB gains used: {result.info['wb_gains']}")

tab_step, tab_grid, tab_cmp, tab_dm = st.tabs(
    ["Step through stages", "All stages", "Compare with reference", "Demosaic shoot-out"])

with tab_step:
    stage = st.select_slider("Pipeline stage", options=list(STAGE_NAMES), value=STAGE_NAMES[-1])
    c1, c2, c3 = st.columns(3)
    boost = c1.checkbox("Brighten linear stages for display", True,
                        help="Stages 0-5 hold linear data, which looks very dark on screen. "
                             "This applies a display-only stretch + gamma.")
    cfa_col = c2.checkbox("Show mosaic in filter colours", True)
    show_zoom = c3.checkbox("4x zoom", False)

    img = to_display(result.stages[stage], stage, boost, pattern, cfa_col)
    if show_zoom:
        zx = st.slider("Zoom centre x", 0.0, 1.0, 0.5, 0.01)
        zy = st.slider("Zoom centre y", 0.0, 1.0, 0.5, 0.01)
        img = zoom(img, zx, zy)
    left, right = st.columns([3, 2])
    left.image(img, caption=stage, width="stretch", clamp=True)
    right.markdown(f"### {stage}")
    right.write(STAGE_NOTES[stage])
    if is_linear_stage(stage) and stage != STAGE_NAMES[0]:
        right.caption("Linear data" + (" (display stretch on)" if boost else ""))

with tab_grid:
    boost_g = st.checkbox("Brighten linear stages", True, key="boost_grid")
    cols = st.columns(4)
    for i, name in enumerate(STAGE_NAMES):
        cols[i % 4].image(to_display(result.stages[name], name, boost_g, pattern, True),
                          caption=name, width="stretch", clamp=True)

with tab_cmp:
    ref = sample.reference
    ours = result.final
    st.markdown(f"**Left:** this ISP · **Right:** {sample.reference_label}")
    a, b = st.columns(2)
    a.image(ours, width="stretch", clamp=True)
    b.image(ref, width="stretch", clamp=True)
    if ref is not None and ref.shape == ours.shape:
        m1, m2 = st.columns(2)
        psnr = peak_signal_noise_ratio(ref, ours, data_range=1.0)
        ssim = structural_similarity(ref, ours, channel_axis=2, data_range=1.0)
        m1.metric("PSNR vs reference", f"{psnr:.2f} dB")
        m2.metric("SSIM vs reference", f"{ssim:.3f}")
    if sample.simulated:
        st.info("The reference is the photo the Bayer data was simulated from, so with the "
                "default settings the gap is only demosaicing, noise and clipping.")
    else:
        st.info("The reference is the JPEG the camera wrote alongside the RAW. The camera's "
                "own tone curve, noise reduction and colour rendering are proprietary, so the "
                "two will not match exactly. Try exposure, contrast and denoise to get close.")
    if st.checkbox("Show 4x zoom of both", False):
        zx = st.slider("x", 0.0, 1.0, 0.5, 0.01, key="cx")
        zy = st.slider("y", 0.0, 1.0, 0.5, 0.01, key="cy")
        a2, b2 = st.columns(2)
        a2.image(zoom(ours, zx, zy), width="stretch", clamp=True)
        b2.image(zoom(ref, zx, zy), width="stretch", clamp=True)

with tab_dm:
    st.write("Every demosaicer on the same black-level-corrected mosaic, with the camera's white balance, colour matrix and sRGB gamma (no denoise or sharpening), "
             "zoomed 4x. Use the test chart input to see moire and false colour.")
    zx = st.slider("x", 0.0, 1.0, 0.5, 0.01, key="dx")
    zy = st.slider("y", 0.0, 1.0, 0.3, 0.01, key="dy")
    lin = black_level_correct(sample.raw, black, white)
    cols = st.columns(len(DEMOSAIC_METHODS) + (1 if sample.simulated else 0))
    for col, method in zip(cols, DEMOSAIC_METHODS):
        rgb = demosaic(lin, pattern, method) * np.asarray(sample.camera_wb, np.float32)
        rgb = color_correct(rgb, sample.ccm)
        col.image(zoom(srgb_gamma(rgb * 2 ** ev), zx, zy), caption=method,
                  width="stretch", clamp=True)
    if sample.simulated:
        cols[-1].image(zoom(sample.reference, zx, zy), caption="ground truth",
                       width="stretch", clamp=True)
