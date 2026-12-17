# Hajj/Umrah Crowd Density Estimator

Estimates how dense a crowd is from an elevated camera, draws a density heat-map
and labels each area **safe**, **caution** or **overcrowded**. In video it also
tracks how fast the crowd is building up and warns before an area tips over,
because the rate of increase is a more useful safety signal than the count alone.
A live dashboard splits the camera view into named zones (a gate, a ramp, a
platform edge), animates the heat-map over time, draws which way the crowd is
walking, and raises an alarm when one zone stays over its limit.

CSE381 Computer Vision, catalog project 17 (Tier 3, capstone).

![CNN heat-map on a Hajj photo](assets/results/kaaba_hajj_cnn.jpg)

## Pipeline

| Stage | What it does | Code |
|-------|--------------|------|
| Ground truth | Head annotations become density maps (one unit Gaussian per head; geometry-adaptive width, as in MCNN), so the map sums to the head count | `crowd/data.py` |
| 1. Classical baseline | Cuts the image into 64 px cells, measures edge density, gradient energy, FAST corners and fine texture, and learns a cells-to-heads regression (gradient-boosted trees, or ridge) | `crowd/classical.py`, `train_classical.py` |
| 2. Lightweight CNN | 0.74M-parameter density regressor (VGG-style front end at stride 8 + dilated back end, a narrow CSRNet). Trains from scratch on a CPU. An optional MobileNetV2 variant uses ImageNet weights | `crowd/model.py`, `train_cnn.py` |
| 3. Safety levels | Converts people per pixel into people per m² with a per-row ground scale, smooths over ~1.5 m, thresholds at 2 and 4 people/m², and renders the heat-map, level outlines and a status banner | `crowd/safety.py`, `infer.py` |
| Live zone dashboard | Fading heat-map over time, crowd-motion arrows from dense optical flow, per-zone counts with a dwell-time alarm, an empty-scene correction for fixed cameras, and a map of where people spent the most time | `crowd/zones.py`, `flow_heatmap.py` |
| Stretch: rate of increase | Samples video frames, smooths the count, fits the slope over a 10 s window, flags RISING / RISING FAST, and projects the seconds left until the densest 10% of the crowd reaches the overcrowded threshold | `monitor_video.py` |

## Results

ShanghaiTech Part A test set (182 images, 501 people per image on average; dense
crowds, the closest public match to Hajj scenes). Lower is better.

| Method | MAE | RMSE |
|---|---:|---:|
| Always predict the training-set mean count | 304.1 | 370.0 |
| Classical: edge/texture features + ridge regression | 255.7 | 351.5 |
| Classical: edge/texture features + gradient-boosted trees | 200.6 | 296.4 |
| Lightweight CNN (0.74M params, from scratch, 40 epochs) | 114.1 | 184.1 |

The small CNN lands close to the original MCNN result while training in about
35 minutes on a 4-core CPU with no pretrained weights. For
reference, published models reach MAE 110 (MCNN, 2016) and 68.2
(CSRNet, 2018) on the same split. A GPU and the pretrained `--model mobilenet`
option should close much of that gap.

ShanghaiTech Part B test set (316 street scenes, 124 people per image on average;
sparser crowds seen from above street level). This model drives the live dashboard.

| Method | MAE | RMSE |
|---|---:|---:|
| Always predict the training-set mean count | 71.9 | 95.2 |
| Lightweight CNN (0.74M params, from scratch, best of 40 epochs: epoch 30) | 21.4 | 38.2 |

For reference, MCNN reports MAE 26.4 and CSRNet 10.6 on Part B.

### Heat-maps on real Hajj photos

| Classical baseline | Lightweight CNN |
|---|---|
| ![](assets/results/haram_last_day_classical.jpg) | ![](assets/results/haram_last_day_cnn.jpg) |
| ![](assets/results/haram_night_classical.jpg) | ![](assets/results/haram_night_cnn.jpg) |

The classical baseline responds to any busy texture, so it also lights up
building windows and arches. The CNN has learned what heads look like and keeps
the density on the crowd.

### Live zone dashboard on real footage

A safety officer does not watch one number for the whole frame; they watch
places. `flow_heatmap.py` turns the density estimator into a control-room view:

- **Animated heat-map.** Each frame's density is blended into an exponential
  moving average with a 1 s half-life, so the colour follows people smoothly
  instead of flickering.
- **Crowd motion.** Dense optical flow (Farnebäck) between sampled frames,
  averaged per 48 px cell and weighted by the density, so arrows appear only
  where people are and show where they are heading and how fast (arrow length =
  distance covered in one second).
- **Zones and alarms.** Named polygons from a JSON file, each with a limit in
  people/m² or a head count (a capacity). A zone turns WATCH at 70% of its limit
  and ALERT only after staying over the limit for 3 s; it clears only after 3 s
  below 85% of the limit. The dwell time ignores someone briefly walking through
  and the gap between the two levels stops a zone sitting at the limit from
  flickering on and off.
- **Empty-scene correction.** With a fixed camera, some clutter (a sign, traffic
  cones) looks like heads to the model in every frame. The script builds a
  median background from 40 frames spread over the clip, so walkers vanish, runs
  the model on it once and subtracts that density from every frame. On the clip
  below this removes about 4 phantom people per frame.
- **Dwell map.** The time-averaged density over the clip, drawn over the empty
  background: where people spent their time, the spots a planner would widen.

The clip is real: 79 s of people walking through a campus crossing, filmed from
a first-floor window (PETS 2009, through OpenCV's sample data). It is a quiet
scene, so the zone limits are small head counts (Crossing: 4 people) rather
than the 4 people/m² used for dense crowds. At 9 s the Part B model
counts 7 people in view, the number visible in the frame. At 5 s a group stops to talk at the
crossing while others walk past; the Crossing count passes 4, the alarm fires
after the 3 s dwell, and it clears at 16 s once the group has moved on.

![Live zone dashboard: animated heat-map, motion arrows and zone alarms](assets/results/flow/vtest_cnn_dashboard.gif)

| Zone counts over the whole clip | Where people spent time |
|---|---|
| ![](assets/results/flow/vtest_cnn_zone_timeline.png) | ![](assets/results/flow/vtest_cnn_dwell.jpg) |

Alert log ([vtest_cnn_alerts.json](assets/results/flow/vtest_cnn_alerts.json)):
Crossing alert at 5.0 s, cleared at 15.8 s; no other zone reached its limit.
West path came closest (2.6 of 3 people at 31 s, WATCH).

For a Hajj gate or a metro platform, the same zone file takes density limits
instead of head counts, using the calibrated ground scale:

```json
{"size": [1920, 1080], "zones": [
  {"name": "Jamarat ramp", "polygon": [[200, 400], [900, 380], [950, 1000], [150, 1050]], "limit_ppm2": 4},
  {"name": "Platform edge", "polygon": [[1000, 600], [1900, 560], [1900, 760], [1000, 820]], "limit_ppm2": 3}
]}
```

### Rate-of-increase warning (simulated)

No openly licensed overhead Hajj video was available to download, so this demo
is simulated: `monitor_video.py --simulate-pan` slides a fixed-size window across
the "last day of Hajj" photo, from the sparse corner into the packed centre, which
looks to the tracker like a crowd building up. The same script takes
`--video clip.mp4` for real footage.

![Count and rate of change over time](assets/results/haram_last_day_simulated_cnn_timeline.png)

![A frame of the warning overlay](assets/results/monitor_frame.jpg)

## How to run

```bash
cd crowd-density-estimator
pip install -r requirements.txt

# 1. Data: ShanghaiTech parts A and B (~170 MB) into data/ShanghaiTech
python scripts/download_shanghaitech.py

# 2. Train
python train_classical.py --part A                 # ~2 min
python train_cnn.py --part A --epochs 40           # ~35 min on 4 CPU cores
# python train_cnn.py --part A --model mobilenet   # pretrained backbone, needs a GPU to be quick

# 3. Evaluate on the test split
python evaluate.py --part A \
    --classical outputs/classical/classical_gbr_partA.pkl \
    --cnn outputs/cnn/light_partA.pt

# 4. Heat-maps with safety levels
python infer.py assets/demo_inputs/*.jpg --weights outputs/cnn/light_partA.pt

# 5. Density over time
python monitor_video.py --video plaza.mp4 --weights outputs/cnn/light_partA.pt
python monitor_video.py --simulate-pan assets/demo_inputs/haram_last_day.jpg \
    --weights outputs/cnn/light_partA.pt --px-per-m-top 25 --px-per-m-bottom 25

# 6. Live zone dashboard (real clip, ~8 MB from OpenCV's sample data)
python train_cnn.py --part B --epochs 40           # street-scene model, ~45 min on 4 CPU cores
python scripts/download_demo_video.py
python flow_heatmap.py --video data/videos/vtest.avi --zones assets/zones/vtest_zones.json \
    --weights outputs/cnn/light_partB.pt --px-per-m-top 15 --px-per-m-bottom 84 --calibrated \
    --heat-max 0.6 --gif-range 2 22 --gif-width 560
# -> outputs/flow/: dashboard MP4 + GIF, per-zone CSV, alert log, timeline, dwell map

python -m pytest   # unit tests
```

Datasets, weights and everything in `outputs/` stay out of git (see the root `.gitignore`).

### Calibrating the safety levels

People per m² needs to know how many pixels make a metre on the ground. For an
elevated camera that changes with distance, so the tools take the scale at the
top and bottom rows of the frame and interpolate between them:

```bash
python infer.py frame.jpg --weights ... --px-per-m-top 18 --px-per-m-bottom 45 --calibrated
```

To measure it, find something of known length on the ground near the top and
near the bottom of the frame (floor tiles, lane markings, a barrier) and divide
its length in pixels by its length in metres. **The defaults (25 and 50 px/m) are
placeholders**, so the overlay says "UNCALIBRATED" unless `--calibrated` is passed.

The thresholds (`--caution 2 --overcrowded 4` people/m²) follow common crowd-safety
guidance (Fruin's level of service; G. Keith Still's crowd-science work): free
movement below about 2, restricted between 2 and 4, and rising crush risk above
about 4 to 5 in a moving crowd. They are starting points, not official limits.

## Data and licences

- ShanghaiTech: Y. Zhang, D. Zhou, S. Chen, S. Gao, Y. Ma, "Single-Image Crowd
  Counting via Multi-Column Convolutional Neural Network", CVPR 2016. Research use.
- CSRNet (the inspiration for the dilated back end): Y. Li, X. Zhang, D. Chen, CVPR 2018.
- Demo video: `vtest.avi` from OpenCV's sample data
  ([opencv/samples/data](https://github.com/opencv/opencv/tree/4.12.0/samples/data)), which is
  view 001 of sequence S2.L1 of the PETS 2009 benchmark: J. Ferryman and A. Shahrokni,
  "PETS2009: Dataset and Challenge", IEEE PETS Workshop, 2009. Provided for research use;
  downloaded by `scripts/download_demo_video.py` and not committed. The dashboard GIF and
  images in `assets/results/flow/` are derived from it.
- Demo photos: see [assets/demo_inputs/SOURCES.md](assets/demo_inputs/SOURCES.md)
  (CC BY / CC BY-SA). The overlays in `assets/results/` built from them carry the same licences.

## Limitations and next steps

### Design choices

- **Dataset:** ShanghaiTech Part A for training and evaluation, because its crowds
  are the densest. Part B (sparser street scenes) works with `--part B`.
- **Data source:** the official Dropbox link is tried first; when that fails, the
  script falls back to a public GitHub mirror of the same files.
- **CNN size:** kept small enough to train on a laptop CPU in about half an hour,
  since ImageNet weights could not be downloaded on the training machine.
- **Dashboard model:** ShanghaiTech Part B, because the demo clip shows a few
  people at street level. The Part A model, trained on very dense crowds of tiny
  heads, put most of its density on signs and cones in this scene.
- **Ground scale of the demo clip:** measured from walking people, taking an adult
  as 1.7 m tall: about 44 px/m at row 240 and 63 px/m at row 400, extrapolated
  to 15 px/m at the top row and 84 px/m at the bottom.
- **Zone polygons:** the density map puts each person at their head, so zones are
  drawn to cover where heads appear, a little above the ground they guard.
- **Overall status:** the worst level covering at least 5% of the frame.
- **Rate window:** no trend is reported until 5 s of history exist, to avoid false alarms at start-up.
- **Rate alerts:** RISING at 10% per minute, RISING FAST at 25% per minute.
- **Demo images:** three openly licensed Hajj photos from Wikimedia Commons;
  sources and licences are in [assets/demo_inputs/SOURCES.md](assets/demo_inputs/SOURCES.md).

- Counts on Hajj photos are not checked against ground truth; there are no
  public head annotations for them. Treat the numbers as estimates.
- The per-row ground scale ignores lens distortion and ground that is not flat.
- The zone limits in the demo are head counts chosen for a quiet campus scene, not
  safety limits; real deployments would set them per zone from capacity studies.
- Optical flow is measured between frames 0.2 s apart; very fast or very slow
  movement, and dense crowds where everyone moves together, need tuning of the
  cell size and speed threshold.
- The empty-scene correction assumes a fixed camera and a scene that is empty in
  more than half of the sampled frames at each spot; a permanently packed area
  would be subtracted away. Use a background recorded when the site is empty.
- The simulated video shows the alert logic working, not real crowd dynamics.
- Densities in people/m² on the demo photos use the placeholder ground scale, since
  the real scale of those scenes is unknown.
- ShanghaiTech has few scenes with white ihram clothing, so a model fine-tuned on
  annotated Hajj footage would do better.

## Project layout

```
crowd-density-estimator/
├── crowd/
│   ├── data.py          # ShanghaiTech loader and density maps
│   ├── classical.py     # hand-crafted features + gradient-boosting baseline
│   ├── model.py         # light CNN (and MobileNet option)
│   ├── estimators.py    # common interface for both
│   ├── safety.py        # people/m², safety levels, rate-of-increase alerts
│   └── zones.py         # zones, dwell-time alarms, heat memory, crowd motion
├── scripts/             # download_shanghaitech.py, download_demo_video.py
├── train_classical.py / train_cnn.py / evaluate.py
├── infer.py             # heat-maps with safety levels
├── monitor_video.py     # density over time and alerts
├── flow_heatmap.py      # live zone dashboard (animated heat-map, motion, zone alarms)
├── assets/              # demo inputs (with SOURCES.md), zone files and results
└── tests/
```
