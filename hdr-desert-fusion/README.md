# Multi-Exposure HDR Fusion for Harsh Desert Lighting

CSE381 Computer Vision, Project 10 (Tier 2).

Outdoor Egyptian scenes often hold blinding sun and deep shadow in the same
frame. One photo can't keep both: expose for the sand and the shade goes black,
expose for the shade and the sky blows out. This project merges a bracket of
3 to 5 exposures into one high dynamic range radiance map and tone maps it back
to an 8-bit image that keeps detail in both.

![Synthetic desert bracket (top) and the four results (bottom)](docs/synthetic_comparison.jpg)

## Pipeline

| Step | What it does | Code |
|------|--------------|------|
| 1. Load bracket | Reads 3 to 5 images and their exposure times (from `exposures.csv`, EXIF, or file names like `dune_1-250.jpg`) | `hdr_fusion/io.py` |
| 2. Align | Median Threshold Bitmap alignment (Ward 2003) to undo handheld shake | `hdr_fusion/align.py` |
| 3. Linearize | Undo the camera's gamma, either with the standard sRGB curve or by recovering the real response curve from the bracket (Debevec and Malik 1997) | `hdr_fusion/crf.py` |
| 4. Weighted merge | Per pixel, average `ln E = g(Z) - ln t` over the exposures, trusting mid-tones and ignoring clipped or crushed values (triangle weight) | `hdr_fusion/merge.py` |
| 5. Tone map | Compress the radiance map to 8 bits: Reinhard global, a bilateral base/detail local operator, and OpenCV's Drago for reference | `hdr_fusion/tonemap.py` |
| Baseline | Mertens exposure fusion, which blends the 8-bit frames directly without a radiance map | `hdr_fusion/fusion.py` |
| Stretch goal | Ghost removal for slight motion between exposures | `hdr_fusion/deghost.py` |

Everything except the Drago comparison is written with NumPy and basic OpenCV
calls, so each step can be explained line by line.

### Changes for desert scenes

Desert brackets break some of the textbook methods, so a few steps differ from
the papers:

- **Alignment.** In the long exposures most pixels (sky, sand) are clipped at
  255, so Ward's median threshold is 255 and the bitmap carries no information.
  The code thresholds both frames at a percentile inside the range that is
  unclipped in both. It aligns each frame to its neighbour and chains the
  offsets to the reference frame. It also normalises the bitmap error by the
  compared area.
- **Response curve.** The sample pixels are spread across the 0 to 255 range
  of every exposure, not just the middle one. The poorly measured top of the
  curve (above 225) is replaced by a straight-line continuation. Each channel
  is pinned to sRGB in the mid-tones so the free per-channel offset doesn't tint
  the image. Samples that land on moving objects are rejected and the curve is
  solved again.
- **Sun.** The sun disk is clipped in every exposure. Pixels with no valid
  exposure fall back to the darkest frame, so the sun isn't left as a hole.

### Ghost removal (stretch goal)

The middle exposure is the reference. For every other exposure, wherever the
reference is well exposed, the code predicts what that exposure should have
recorded and compares:

- if both pixels are well exposed and their log radiances differ by more than
  0.5 (about 1.65x), that pixel moved;
- if the recorded 8-bit value is far from the predicted one, that pixel moved
  too. This catches a dark figure that is crushed to black in a short exposure.

Moved pixels get weight 0 in that exposure (dilated and feathered), so the
merge falls back to the reference there. The same weights are passed to
Mertens fusion.

![Walking figure: plain merge, detected ghost mask, merge with ghost removal](docs/ghost_removal.jpg)

## Results

### Synthetic bracket

Before any real photos exist, `hdr_fusion/synth.py` renders a desert scene with
known radiance. The scene has a sky, the sun, sunlit sand, a sunlit building
with windows, a rock overhang with a shaded checkered sign, and a dark doorway
with a faint inscription. The radiance range is about 6 orders of magnitude. It
is rendered through a phone-like tone curve with noise, at 5 exposures 2 EV
apart, with random handheld shifts of up to 4 px. The walking figure is
optional. Because the true radiance is known, the merge can be scored.

Radiance error (scale-invariant RMSE of log luminance, sun disk excluded; lower is better):

| Run | log RMSE |
|-----|----------|
| Debevec curve, static scene | **0.014** |
| sRGB gamma assumed, static scene | 0.071 |
| Walking figure, no ghost removal | 0.189 |
| Walking figure, with ghost removal | **0.014** |

Output quality (static scene). Clipped means the share of pixels blown to white.
Detail means the mean gradient magnitude in the darkest and brightest 15% of the
scene (higher means more texture survives):

| Image | Clipped white | Shadow detail | Highlight detail |
|-------|---------------|---------------|------------------|
| Best single exposure (middle) | 27.6% | 22.4 | 0.6 |
| Reinhard global | 0.4% | 17.1 | 4.8 |
| Local (bilateral base/detail) | 0.0% | 35.0 | 6.2 |
| Drago (OpenCV) | 0.0% | 21.4 | 4.4 |
| Mertens exposure fusion | 0.0% | 37.4 | 8.3 |

Some notes on these numbers:

- Every method removes the blown-out sky and sand.
- The local operator and Mertens fusion keep the most texture in the shade.
- Mertens has no radiance map, so it can't give a physically meaningful HDR
  file. It also leaves a dark halo along the rock edge, which is visible in the
  figure above.
- These are synthetic numbers. They show the code works; the real-photo
  results are in the next section.

### Real photos

Sets and licences are listed under [Data and licences](#data-and-licences).

```bash
python scripts/download_samples.py            # all sets
python run_hdr.py --input data/memorial --out outputs/memorial
python run_hdr.py --input data/horse-stable --deghost --out outputs/horse-stable
```

Memorial Church, all 8 exposures merged with the recovered Debevec curve. MTB
found no shift, which is correct because the set was shot on a tripod:

| Image | Clipped white | Shadow detail | Highlight detail |
|-------|---------------|---------------|------------------|
| Middle exposure (0.5 s) | 1.2% | 6.4 | 113.2 |
| Reinhard global | 0.0% | 29.3 | 84.4 |
| Local (bilateral base/detail) | 0.1% | 46.3 | 102.2 |
| Drago (OpenCV) | 0.0% | 15.8 | 42.7 |
| Mertens exposure fusion | 0.0% | 64.6 | 139.4 |

On a real scene, the merge brings the dark nave from 6 to between 29 and 65
gradient units of detail without blowing the skylight. The local operator and
Mertens keep the most texture. Reinhard and Drago flatten the bright windows a
little: their highlight detail is lower than the single middle frame's. This is
an indoor scene, so it is only a stand-in until the desert brackets below are
shot.

## How to run

```bash
pip install -r requirements.txt

# Synthetic scene, no camera needed
python run_hdr.py --synthetic --out outputs/synthetic
python run_hdr.py --synthetic --motion --deghost --out outputs/deghost

# Your own bracket: a folder with 3-5 images
python run_hdr.py --input data/pyramids_bracket --deghost --out outputs/pyramids

# Options
#   --crf gamma|debevec   assume sRGB, or recover the curve (default: debevec)
#   --no-align            skip MTB alignment (tripod shots)
#   --save-bracket        with --synthetic, also write the rendered frames

pytest -q tests
```

Each run writes the following to `--out`:

- `radiance.hdr`: the radiance map, which opens in GIMP, Photoshop or Luminance HDR
- `tonemap_{reinhard,local,drago,mertens}.png`
- `comparison.png`: the bracket on top and the results below
- `response.png` and `response.npy`: the recovered camera curve
- `ghost_mask.png`, when ghost removal is on
- `metrics.json`

`outputs/` and `data/` are git-ignored.

### Exposure times for your own photos

The loader looks for exposure times in this order:

1. `exposures.csv` in the folder, with the columns `filename,exposure_time`. Times can be fractions such as `1/250`.
2. EXIF `ExposureTime`. This is kept by most cameras and by phone apps that save the original files.
3. The file name, for example `dune_1-250.jpg`, `dune_1_250.jpg` or `dune_0.5s.jpg`.

## Data and licences

`scripts/download_samples.py` fetches real, published exposure brackets into
`data/` (git-ignored) and writes an `exposures.csv` and a `SOURCE.txt` with
the license for each set. No downloaded photos are committed.

| Set | What | Author and license | Status |
|-----|------|--------------------|--------|
| `memorial` | Stanford Memorial Church: bright skylight and stained glass, dark nave. 8 exposures, 2 EV apart, 1/512 s to 32 s | Paul Debevec, from the 1997 HDR paper, fetched from OpenCV's `opencv_extra` test data. For research and teaching only, not an open license, so do not redistribute | Run here, results below |
| `horse-stable` | Horse stable, 3 handheld frames 1 EV apart (1/160, 1/80 and 1/40 s) | Nevit Dilmen, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Stable_P1000984.JPG), CC BY-SA 3.0 | Not run yet: Wikimedia's image server rate-limited the automated download. Run the script again later |

The synthetic desert bracket is rendered by the code, so it has no licence restrictions.

## What to capture yourself

The code runs end to end on synthetic data. The real results and report need
these photos:

- [ ] **4 to 6 high-contrast outdoor scenes**, each with sun and deep shadow in
  frame. Good options are a building entrance or archway at midday, a
  colonnade or covered walkway with sunlit ground, a shaded doorway or window
  looking out onto bright sand or sky, and a palm or tree with the sky behind
  it.
- [ ] **For each scene, a bracket of 3 to 5 exposures 1 to 2 EV apart**, for
  example 1/2000, 1/500, 1/125, 1/30 and 1/8 s. Fixed ISO, fixed white
  balance and fixed focus are best. Use a pro or manual camera app, or the
  phone's bracketing (AEB) mode. Avoid the phone's own HDR mode, since we want
  the raw bracket and not its merged result.
- [ ] **A tripod or a steady surface** for at least 2 scenes, and **1 or 2
  handheld brackets** to show the alignment working.
- [ ] **1 or 2 scenes with slight motion**, such as a person walking or palm
  leaves moving, to show ghost removal.
- [ ] **The phone's own HDR photo of the same scene**, as a before and after
  comparison for the report.
- [ ] Keep the original files so EXIF survives, or write an `exposures.csv`.
  Put each scene in its own folder under `data/` (git-ignored).

## Limitations and next steps

### Assumptions and open questions

These are guesses until confirmed:

- *Default curve.* Debevec curve recovery is the default and sRGB gamma is the
  fallback. The brief only says "undo gamma", so `--crf gamma` follows it
  literally.
- *Tone mapping operators.* The brief doesn't name one. I included Reinhard
  global, a local operator and Drago, plus Mertens fusion as a baseline that
  needs no radiance map.
- *Ghost removal.* It uses reference-frame rejection, which is simple and
  explainable. It isn't a full optical-flow method. Large motion, or motion
  in regions clipped in the reference frame, won't be fixed.
- *Alignment.* It corrects translation only, not rotation. Handheld brackets
  with visible rotation need a tripod or a homography step, which could be a
  later extension.

## Project layout

```
hdr-desert-fusion/
├── hdr_fusion/
│   ├── io.py         # load a bracket and its exposure times
│   ├── align.py      # MTB alignment
│   ├── crf.py        # gamma or Debevec camera response
│   ├── merge.py      # weighted radiance merge
│   ├── deghost.py    # ghost removal (stretch goal)
│   ├── fusion.py     # Mertens exposure fusion
│   ├── tonemap.py    # tone-mapping operators
│   ├── metrics.py    # quality measures
│   └── synth.py      # synthetic desert bracket with ground truth
├── run_hdr.py        # command-line entry point
├── scripts/download_samples.py
├── tests/
└── docs/             # figures
```

## References

- P. Debevec and J. Malik, *Recovering High Dynamic Range Radiance Maps from Photographs*, SIGGRAPH 1997.
- G. Ward, *Fast, Robust Image Registration for Compositing High Dynamic Range Photographs from Hand-Held Exposures*, JGT 2003.
- E. Reinhard et al., *Photographic Tone Reproduction for Digital Images*, SIGGRAPH 2002.
- F. Durand and J. Dorsey, *Fast Bilateral Filtering for the Display of High-Dynamic-Range Images*, SIGGRAPH 2002.
- T. Mertens, J. Kautz and F. Van Reeth, *Exposure Fusion*, Pacific Graphics 2007.
- E. A. Khan, A. O. Akyüz and E. Reinhard, *Ghost Removal in High Dynamic Range Images*, ICIP 2006.
