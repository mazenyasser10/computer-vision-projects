# Hajj/Umrah Crowd Density Estimator

Estimates how dense a crowd is from an elevated camera, draws a density heat-map
and labels each area **safe**, **caution** or **overcrowded**. In video it also
tracks how fast the crowd is building up and warns before an area tips over,
because the rate of increase is a more useful safety signal than the count alone.

CSE381 Computer Vision, catalog project 17 (Tier 3, capstone).

![CNN heat-map on a Hajj photo](assets/results/kaaba_hajj_cnn.jpg)

## Pipeline

| Stage | What it does | Code |
|-------|--------------|------|
| Ground truth | Head annotations become density maps (one unit Gaussian per head; geometry-adaptive width, as in MCNN), so the map sums to the head count | `crowd/data.py` |
| 1. Classical baseline | Cuts the image into 64 px cells, measures edge density, gradient energy, FAST corners and fine texture, and learns a cells-to-heads regression (gradient-boosted trees, or ridge) | `crowd/classical.py`, `train_classical.py` |
| 2. Lightweight CNN | 0.74M-parameter density regressor (VGG-style front end at stride 8 + dilated back end, a narrow CSRNet). Trains from scratch on a CPU. An optional MobileNetV2 variant uses ImageNet weights | `crowd/model.py`, `train_cnn.py` |
| 3. Safety levels | Converts people per pixel into people per m² with a per-row ground scale, smooths over ~1.5 m, thresholds at 2 and 4 people/m², and renders the heat-map, level outlines and a status banner | `crowd/safety.py`, `infer.py` |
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

### Heat-maps on real Hajj photos

| Classical baseline | Lightweight CNN |
|---|---|
| ![](assets/results/haram_last_day_classical.jpg) | ![](assets/results/haram_last_day_cnn.jpg) |
| ![](assets/results/haram_night_classical.jpg) | ![](assets/results/haram_night_cnn.jpg) |

The classical baseline responds to any busy texture, so it also lights up
building windows and arches. The CNN has learned what heads look like and keeps
the density on the crowd.

### Rate-of-increase warning (simulated)

I could not find an openly licensed overhead Hajj video to download, so this demo
is synthetic: `monitor_video.py --simulate-pan` slides a fixed-size window across
the "last day of Hajj" photo, from the sparse corner into the packed centre, which
looks to the tracker like a crowd building up. Run the same script with
`--video your_clip.mp4` for real footage.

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
a guess**, and the overlay says "UNCALIBRATED" until you pass `--calibrated`.

The thresholds (`--caution 2 --overcrowded 4` people/m²) follow common crowd-safety
guidance (Fruin's level of service; G. Keith Still's crowd-science work): free
movement below about 2, restricted between 2 and 4, and rising crush risk above
about 4 to 5 in a moving crowd. They are starting points, not official limits.

## Data and licences

- ShanghaiTech: Y. Zhang, D. Zhou, S. Chen, S. Gao, Y. Ma, "Single-Image Crowd
  Counting via Multi-Column Convolutional Neural Network", CVPR 2016. Research use.
- CSRNet (the inspiration for the dilated back end): Y. Li, X. Zhang, D. Chen, CVPR 2018.
- Demo photos: see [assets/demo_inputs/SOURCES.md](assets/demo_inputs/SOURCES.md)
  (CC BY / CC BY-SA). The overlays in `assets/results/` built from them carry the same licences.

## What to capture yourself

The model trains on ShanghaiTech, so own footage is only needed for the demo and for calibration.

- **Elevated-viewpoint video:** 1–3 clips of 1–2 minutes from a fixed, high position (a balcony, stairwell or bridge over a busy plaza, mall atrium or campus event), phone on a stand, 1080p. Run it with `monitor_video.py --video your_clip.mp4`.
- **Calibration reference:** in the same view, something of known length on the ground near the top and near the bottom of the frame (floor tiles, lane markings, a barrier). Measure it so `--px-per-m-top/--px-per-m-bottom` can replace the 25/50 px/m guess.
- **Ground truth (optional):** count the people in 5–10 frames by hand to check the counts on your own footage.

## Limitations and next steps

### Design choices (open to change)

- **Dataset:** ShanghaiTech Part A for training and evaluation, because its crowds
  are the densest. Part B (sparser street scenes) works with `--part B`.
- **Data source:** the official Dropbox link is tried first; when that fails, the
  script falls back to a public GitHub mirror of the same files.
- **CNN size:** kept small enough to train on a laptop CPU in about half an hour,
  since ImageNet weights could not be downloaded on the training machine.
- **Overall status:** the worst level covering at least 5% of the frame.
- **Rate window:** no trend is reported until 5 s of history exist, to avoid false alarms at start-up.
- **Rate alerts:** RISING at 10% per minute, RISING FAST at 25% per minute.
- **Demo images:** three openly licensed Hajj photos from Wikimedia Commons;
  sources and licences are in [assets/demo_inputs/SOURCES.md](assets/demo_inputs/SOURCES.md).

- Counts on Hajj photos are not checked against ground truth; there are no
  public head annotations for them. Treat the numbers as estimates.
- The per-row ground scale ignores lens distortion and ground that is not flat.
- The simulated video shows the alert logic working, not real crowd dynamics.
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
│   └── safety.py        # people/m², safety levels, rate-of-increase alerts
├── scripts/download_shanghaitech.py
├── train_classical.py / train_cnn.py / evaluate.py
├── infer.py             # heat-maps with safety levels
├── monitor_video.py     # density over time and alerts
├── assets/              # demo inputs (with SOURCES.md) and results
└── tests/
```
