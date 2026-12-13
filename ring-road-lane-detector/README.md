# Ring-Road Lane & Vehicle-Edge Detector

CSE381 capstone brief #2. A **classical, explainable** lane-marking detector for Cairo Ring-Road-style
dashcam footage: every step is a plain OpenCV operation with a named parameter, so a reviewer (or a
regulator) can audit it line by line. No neural network, no trained weights.

![Annotated synthetic frames: day with debug overlay, departure warning with vehicle-edge cue, night preset](docs/demo.jpg)

## Pipeline

All stages live in [`lanedet/pipeline.py`](lanedet/pipeline.py), one function each.

| # | Stage | Function | Key parameters (`DetectorConfig`) |
|---|-------|----------|------------------------------------|
| 1 | Grayscale + Gaussian blur (optional CLAHE / white-yellow mask) | `preprocess` | `blur_ksize`, `use_clahe`, `use_color_mask` |
| 2 | Canny edges | `edges` | `canny_low`, `canny_high` |
| 3 | Trapezoidal ROI mask | `apply_roi` | `roi_top_y`, `roi_bottom_y`, `roi_*_x` |
| 4 | Probabilistic Hough transform | `hough_segments` | `hough_threshold`, `hough_min_len`, `hough_max_gap` |
| 5 | Slope-based left/right separation | `split_left_right` | `min_abs_slope`, `max_abs_slope` |
| 6 | Length-weighted line fit `x = m·y + b` per side | `fit_side` | |
| 7 | Temporal smoothing (EMA + outlier rejection + hold-over) | `_SideTracker` | `ema_alpha`, `max_jump_px`, `max_missing_frames` |
| 8 | **Stretch:** lane-departure warning from distance to lane centre | `LaneDetector.process` | `lane_width_m`, `warn_offset_m` |
| 9 | Vehicle-edge cue: nearest long horizontal edge inside the ego lane | `vehicle_edge_cue` | `vehicle_min_edge_len_frac` |

Notes on the choices:

* Lines are fitted as `x = m·y + b` rather than `y = m·x + b` because lane lines are close to vertical in the image.
* The lateral offset converts pixels to metres using the detected lane width at the bottom of the ROI and an
  assumed real lane width of 3.5 m. Positive offset means the car is right of the lane centre.
* Smoothed lines are drawn green when measured this frame and orange when held from earlier frames.
* The **vehicle-edge cue** is the "vehicle-edge" part of the title. Lane paint gives near-vertical edges; the
  bumper and shadow of a lead vehicle give a long horizontal edge. Scanning up from the bottom of the ego lane,
  the first row with a horizontal edge run covering ≥25% of the lane width is marked. It is a cue, not a
  vehicle detector.

## Results

### Real dashcam footage

![Detector on real highway frames (top: still images; bottom: challenge clip, last tile simulated night)](docs/real_demo.jpg)

`fetch_samples.py` downloads 6 still frames and 3 clips of real daytime California highway driving from
[udacity/CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT License, © 2016–2019
Udacity, Inc.; pinned to a fixed commit). They go to `data/udacity/` and are not committed; the frames in
`docs/real_demo.jpg` are annotated crops of them, used under the same licence. With `--make-night` it also
writes darkened "simulated night" copies (gamma, headlight vignette, noise).

These clips have no ground truth, so the numbers are detection rate and stability, not accuracy. Every frame
was checked visually in the still images; the clips were spot-checked.

| config | clip | frames | detection rate % | jitter (px) |
|---|---|---|---|---|
| day | solidWhiteRight | 221 | 100.0 | 0.68 |
| day | solidYellowLeft | 681 | 100.0 | 0.64 |
| day | challenge (curves, concrete bridge, car hood) | 251 | 95.2 | 2.44 |
| night preset | solidWhiteRight_simnight | 221 | 100.0 | 0.68 |
| night preset | solidYellowLeft_simnight | 681 | 100.0 | 0.65 |
| night preset | challenge_simnight | 251 | 97.2 | 2.70 |

The default config ran on these 1280×720 and 960×540 clips with no tuning. Misses on `challenge` are on the
pale concrete bridge, where the yellow line has little contrast with the road. No departure warnings fire
because the driver stays centred (offset 0.1–0.3 m). The vehicle-edge cue sometimes fires on far-away
clutter near the top of the ROI.

Still missing: real night footage and Egyptian roads. Simulated night is darkened day footage, so it keeps
the day's sharp paint edges and is easier than real night.

### Synthetic clips

`lanedet/synth.py` renders a flat 4-lane road through a pinhole camera model (so lane lines converge to a
true vanishing point), with dashed markings moving at ~80 km/h, the ego car weaving ±0.9 m, a lead car, and a
night mode with headlight falloff, oncoming glare and sensor noise. It writes the exact lane boundaries and
offset for every frame.

| config | clip | detection rate % | offset MAE (m) | boundary MAE (px) | warning accuracy % | jitter (px) |
|---|---|---|---|---|---|---|
| day | synthetic_day | 100.0 | 0.07 | 13.5 | 92.0 | 4.2 |
| day config (baseline) | synthetic_night | 100.0 | 0.07 | 13.4 | 92.5 | 4.1 |
| night preset | synthetic_night | 96.0 | 0.08 | 15.7 | 91.5 | 4.6 |

Most of the boundary error is lag from temporal smoothing while the car weaves. Warning errors happen right at
the 0.5 m threshold crossing, for the same reason.

**Honest caveat:** synthetic night is still too clean. The plain day config handles it fine, so these numbers
do not show what the night preset buys on real footage. The real day/night comparison needs the clips below.

## How to run

```bash
pip install -r requirements.txt

# 1a. Download real, MIT-licensed highway dashcam samples (+ simulated-night copies)
python fetch_samples.py --make-night
python evaluate.py data/udacity/test_videos/*.mp4 --also-baseline

# 1b. Generate synthetic day + night clips with ground truth
python -m lanedet.synth --out data/synthetic

# 2. Annotate a clip (add --debug to see the ROI and raw Hough segments)
python detect.py --input data/synthetic/synthetic_day.mp4 --output outputs/day.mp4 --csv outputs/day.csv --debug
python detect.py --input data/synthetic/synthetic_night.mp4 --output outputs/night.mp4 --night

# 3. Robustness report across day/night clips (stretch goal)
python evaluate.py data/synthetic/*.mp4 --also-baseline --report outputs/robustness.md

# 4. Tests
python -m pytest -q tests
```

`detect.py` also accepts a single image. `--night` switches on CLAHE, an adaptive white/yellow paint mask and
lower Canny thresholds. Useful flags for real footage: `--roi-top-y`, `--canny-low/high`, `--lane-width-m`,
`--warn-offset-m`.

`evaluate.py` picks the night preset for any clip with `night` in its file name. It reports detection rate,
availability (including held frames), frame-to-frame jitter and warning rate for every clip, and offset /
boundary error and warning accuracy when a `<clip>.gt.csv` ground-truth file sits next to the clip.

## Data and licences

- **Real dashcam samples:** 6 still frames and 3 clips of daytime California highway driving from [udacity/CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT License, © 2016–2019 Udacity, Inc.), pinned to a fixed commit and downloaded by `fetch_samples.py` into `data/udacity/`. `docs/real_demo.jpg` holds annotated crops of them under the same licence.
- **Synthetic clips:** day and night clips with exact ground truth, generated by `lanedet/synth.py`.
- **Public datasets** if you need more (all need a manual download and their own licence terms): TuSimple lane benchmark, CULane (has a night split), BDD100K (has day/night labels). Search "lane detection dataset" on Kaggle for mirrors.

Datasets and clips are not committed (`data/` and `outputs/` are git-ignored).

## What to capture yourself

**Own footage** (phone on a dashboard mount, landscape, 1080p or 720p, 25–30 fps, lens level and centred):

1. Ring Road, daytime, normal traffic, 3–5 min, staying in one lane.
2. Ring Road, daytime, a few deliberate (safe) lane changes, 2–3 min. Gives real departure events.
3. Ring Road at night, same route, 3–5 min. This is the one the robustness report really needs.
4. Optional hard cases, 1–2 min each: worn/missing paint, low sun glare, heavy congestion, a tunnel or bridge underpass.

Cut each into ~30 s clips and name them with `day` / `night` in the file name so `evaluate.py` picks the right
config. After mounting, check one frame with `--debug` and adjust `--roi-top-y` so the ROI top sits just below
the horizon.

## Limitations and next steps

* Straight-line model: sharp curves are approximated by the chord through the ROI.
* Assumes a fixed, centred camera; set `camera_center_x` if the phone is mounted off-centre.
* Lane width of 3.5 m is an assumption; the metric offset scales with it.
* The vehicle-edge cue only fires when the lead vehicle's base is inside the ROI, and cannot tell a car from a
  shadow or a road patch.

## Project layout

```
ring-road-lane-detector/
├── lanedet/
│   ├── pipeline.py   # all detection stages + LaneDetector
│   ├── overlay.py    # drawing the annotated frame
│   └── synth.py      # synthetic day/night clip generator with ground truth
├── fetch_samples.py  # download real MIT-licensed dashcam samples (+ simulated night)
├── detect.py         # CLI: annotate a video or image
├── evaluate.py       # CLI: robustness report across clips
├── tests/            # pytest on synthetic frames
└── docs/            # demo.jpg (synthetic), real_demo.jpg (Udacity samples, MIT)
```
