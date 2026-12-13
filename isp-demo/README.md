# Build-Your-Own ISP

An interactive, from-scratch camera **image signal processor**: take a Bayer RAW mosaic and step through every stage (black level, demosaic, white balance, colour correction, denoise, tone/gamma, sharpen) with live sliders, then compare the result against a real camera's JPEG.

CSE381 Computer Vision, Project 11 (Build-Your-Own-ISP Demo).

![Step through the pipeline](docs/step-through.png)

## Pipeline

### What's in the app

| Tab | What it shows |
|-----|---------------|
| **Step through stages** | A slider walks through the pipeline one stage at a time, with a short explanation of each stage and an optional 4x pixel zoom. |
| **All stages** | All eight intermediate images side by side. |
| **Compare with reference** | *Stretch goal.* Our output next to the camera's own JPEG (real RAW) or the original photo (simulated RAW), with PSNR and SSIM. |
| **Demosaic shoot-out** | Five demosaicers on the same pixels, zoomed in, next to the ground truth. |

Every stage is controlled from the sidebar. You can also break things on purpose: pick the wrong CFA pattern, set the black level too high, or turn off the colour matrix.

![All stages](docs/all-stages.png)

| # | Stage | Implementation |
|---|-------|----------------|
| 0 | Raw mosaic | 12-bit Bayer data (RGGB, BGGR, GRBG or GBRG) |
| 1 | Black level | subtract black, divide by (white − black), clip to [0, 1] |
| 2 | Demosaic | nearest, bilinear, **Malvar-He-Cutler (2004)** written by hand with 5x5 filters, plus OpenCV VNG and edge-aware for comparison |
| 3 | White balance | camera metadata gains, gray-world, white-patch (99th percentile), or manual R/B gains |
| 4 | Colour correction | 3x3 camera-RGB → linear sRGB matrix (built from the RAW's XYZ→camera matrix for the real sample) |
| 5 | Denoise | bilateral filter (optional) |
| 6 | Tone / gamma | exposure in EV, sRGB / 2.2 / 1.8 / linear curve, optional S-curve contrast |
| 7 | Sharpen | unsharp mask (optional) |

All stages are plain NumPy/OpenCV functions and are unit tested on their own.

## Results

On the real ISS aurora RAW, the default neutral settings score about **19 dB PSNR** against the Nikon JPEG. Setting exposure to +1.25 EV and contrast to 1.0 gets about **29 dB**. The remaining gap is Nikon's proprietary tone curve, noise reduction and colour rendering.

On simulated Bayer input the original photo is the exact ground truth, so the **Compare with reference** tab gives PSNR and SSIM for any choice of stages, and the **Demosaic shoot-out** tab shows the difference between demosaicers on the same pixels.

![Compared with the camera JPEG](docs/compare-camera-jpeg.png)

## How to run

```bash
cd isp-demo
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest tests`.

## Data and licences

### Simulated Bayer (`isp/simulate.py`)

Ordinary sRGB photos are run through the ISP **backwards**: undo the sRGB gamma, map into a made-up camera colour space, apply a warm illuminant, CFA-sample, add shot and read noise, add a black level of 256 DN, and quantise to 12 bits. This is similar to the "unprocessing" model of Brooks et al. (CVPR 2019). Because every parameter is known, the original photo is the ground truth. The sidebar's noise slider scales the sensor noise.

The camera matrix and illuminant in `simulate.py` are **illustrative values chosen to look like a typical DSLR**, not measurements from a real camera.

A synthetic **test chart** (zone plate + saturated colour bars with thin diagonal lines) shows moiré and false colour from demosaicing.

### Real RAW: ISS aurora (Nikon D3S)

A real NEF of an aurora photographed from the International Space Station (NASA ISS030-E-122639). To keep the repo small, `scripts/make_samples.py` shrinks the 4284x2844 mosaic by 5x **while keeping it a valid Bayer mosaic** (each of the four CFA sub-planes is area-averaged on its own), saving `samples/iss_aurora_bayer.png` (16-bit, ~500 KB). The camera's own embedded JPEG is saved at the same size for the comparison tab, and black/white levels, white balance and the colour matrix come from the RAW's metadata (`samples/iss_aurora.json`).

To rebuild the samples, or keep the full-size NEF in `data/` (which is git-ignored):

```bash
python scripts/make_samples.py --keep-nef
```

### Image sources and licences

| File | Source | Licence |
|------|--------|---------|
| `samples/iss_aurora_bayer.png`, `samples/iss_aurora_camera.jpg` | NASA photo ISS030-E-122639 (Nikon D3S NEF), downloaded from the [rawpy test data](https://github.com/letmaik/rawpy/tree/main/test) | Public domain (NASA) |
| `samples/coffee.jpg` | scikit-image sample data, photo by Rachel Michetti, courtesy of Pikolo Espresso Bar | CC0 |
| `samples/chelsea.jpg` | scikit-image sample data, photo by Stefan van der Walt | CC0 |
| `samples/astronaut.jpg` | scikit-image sample data, NASA portrait of astronaut Eileen Collins | Public domain |
| `samples/rocket.jpg` | scikit-image sample data, SpaceX photo of the DSCOVR launch on Falcon 9 | Public domain (released by SpaceX) |

## What to capture yourself

Nothing is required: the brief asks for RAW or simulated-Bayer samples bundled with the repo, and `samples/` has both. To go further, shoot 3–5 RAW (DNG) photos on a phone in Pro mode, including one with a grey card or white paper in the scene so the white-balance options can be compared against a known neutral. Loading DNG files needs a small loader in `isp/samples.py` (not written yet).

## Limitations and next steps

- The course's Lab 9 ISP code was not available, so every stage was written from scratch. If Lab 9 used different stage names or ordering, they are easy to swap in `run_pipeline`.
- The camera matrix and illuminant used for simulated Bayer are illustrative, not measured from a real camera.
- The real-RAW comparison cannot reach the camera JPEG exactly, because the camera's tone curve and noise reduction are proprietary.
- Next steps: a DNG loader for phone RAWs, a learned or guided-filter denoiser, and lens-shading correction.

## Project layout

```
isp-demo/
├── app.py                 # Streamlit app
├── isp/
│   ├── pipeline.py        # the ISP stages + run_pipeline()
│   ├── simulate.py        # sRGB photo -> simulated Bayer RAW
│   └── samples.py         # loads the demo inputs
├── samples/               # small committed inputs (see Data and licences)
├── scripts/make_samples.py
├── tests/test_pipeline.py
└── docs/                  # screenshots
```

## References

- H. S. Malvar, L. He, R. Cutler, "High-quality linear interpolation for demosaicing of Bayer-patterned color images", ICASSP 2004.
- T. Brooks et al., "Unprocessing Images for Learned Raw Denoising", CVPR 2019.
- IEC 61966-2-1 (sRGB transfer function and primaries).
