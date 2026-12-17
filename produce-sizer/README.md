# Photogrammetric Fruit & Produce Sizer

CSE381 Computer Vision, capstone/portfolio **Project 8**. It measures the real-world size of fruit and produce (tomatoes, dates, ...) from **one calibrated photo**, and grades ripeness and size class by colour (the stretch goal).

![example: synthetic scene, photo view and metric top-down view](docs/example.jpg)

*Synthetic test scene. Left: the undistorted photo with outlines and the measured length × width. Right: the metric top-down view, with a 10 mm scale bar.*

## Pipeline

```
chessboard photos ──► camera calibration (K, distortion)          [one time]
                                   │
photo ──► undistort ──► detect reference (ArUco marker / card) ──► plane pose (solvePnP, IPPE)
                                   │                                   │
                                   ▼                                   ▼
               image→plane homography H = (K [r1 r2 t])⁻¹      camera height D above table
                                   │                                   │
                                   ▼                                   │
     metric top-down image (px/mm) + white balance from marker margin   │
                                   │                                   │
                                   ▼                                   │
     segmentation: Otsu on the best channel → morphology → hole fill   │
                   (+ optional watershed split, GrabCut refinement)   │
                                   │                                   │
                                   ▼                                   ▼
     per item: Feret length/width, area, ellipse, volume  ──► parallax (height) correction
                                   │
                                   ▼
     colour features (CIELAB) ──► ripeness stage + size class (rules or learned)
```

### Key ideas

1. **Calibration (Zhang).** `cv2.calibrateCamera` on 10–20 chessboard views gives the intrinsics `K` and lens distortion. Distortion is removed before anything is measured.
2. **Back-projection to the plane.** The reference object has known size, so its 4 corners fix the pose of the table plane (`solvePnP`, IPPE). For points on the table (Z = 0) the image→plane mapping is the homography `H = (K [r1 r2 t])⁻¹`. The photo is warped into a top-down image with a fixed number of pixels per millimetre, so pixel distances become millimetres directly.
3. **Segmentation.** Otsu threshold on the channel that best separates produce from the background. In `auto` mode the code tries Lab chroma, HSV saturation and grey in both polarities, and picks the one with the highest Otsu separability η = σ²_between / σ²_total. Morphological open/close and hole filling clean up the mask. `--split` separates touching items with a watershed. Its seeds come from cutting the mask along the dark creases between fruit (a black-hat filter), or from distance-transform peaks if that finds more. Neighbouring pieces whose union is still convex are merged back together. `--grabcut` refines each outline with GrabCut seeded from the Otsu mask.
4. **Measurements.** These are the max Feret diameter (length) and min Feret diameter (width) from rotating calipers on the convex hull, plus area, equivalent diameter, fitted ellipse, circularity, and an ellipsoid volume estimate `π/6 · L · W²`.
5. **Height (parallax) correction.** A fruit is 3-D. Its outline is at height *h* above the table, so the homography (which assumes Z = 0) magnifies it by `D / (D − h)` about the camera's foot point. Calibration gives the camera height *D* from the marker pose. Assuming a round cross-section (h ≈ W/2) gives the closed form `h = W_meas·D / (2D + W_meas)`, and all lengths are scaled by `(D − h)/D`. On the synthetic set this cuts the error by about 3× (see below).
6. **Stretch goal: ripeness and grade by colour.** CIELAB statistics are computed inside each item (eroded mask, specular highlights dropped). These are mean L\*, a\*, b\*, chroma, hue angle `h_ab = atan2(b*, a*)`, and the fractions of red, green and dark pixels. Two graders are available:
   * **Rule-based profiles** (`--profile tomato | date | generic`). Tomatoes use the 6 USDA colour stages (green → breaker → turning → pink → light red → red) and a USDA-style size class from the minimum diameter. Dates use the Kimri / Khalal / Rutab / Tamr stages and a size class from the length.
   * **Learned grader** (`train-grader`). Add a `label` column to `measurements.csv`, then fit a standardised nearest-centroid classifier on the colour features. It reports leave-one-out accuracy. Use this once you have labelled real photos.

## Results

### Synthetic set (seed 0, 14 calibration views, 6 scenes, 30 items)

| Setting | Detected | Length MAE | Width MAE | Length MAPE | Width MAPE |
|---|---|---|---|---|---|
| Calibrated + height correction (default) | 30/30 | **1.8 mm** | **0.9 mm** | **3.0 %** | **1.9 %** |
| Calibrated, no height correction | 30/30 | 4.5 mm | 3.3 mm | 7.2 % | 6.2 % |
| `--channel chroma` (misses dark dates) | 16/30 | 2.8 mm | 1.7 mm | 4.2 % | 2.7 % |

Calibration RMS is 0.10 px and the focal length is recovered to 0.15 %. The remaining length bias (+1.7 mm) comes mostly from items far from the image centre. There the camera sees part of the fruit's side, so the silhouette is stretched radially. Each item reports `view_angle_deg` and gets `off_axis_warning` when it is more than 20° off-axis. These numbers are on synthetic data, where the true sizes are known exactly. The real-photo check below is qualitative, because no public photo set pairs produce with an ArUco marker and caliper measurements.

## How to run

### Install

```bash
cd produce-sizer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Quick start (no photos needed)

The repo includes a small **ray-traced synthetic generator**. It renders a pinhole camera with real lens distortion, chessboard calibration views, and 3-D ellipsoid "tomatoes" and "dates" with shading, shadows and specular highlights next to an ArUco marker. All sizes are known exactly.

```bash
python -m produce_sizer synth -o data/synthetic           # ~20 PNGs + ground_truth.json
python -m produce_sizer evaluate data/synthetic           # calibrate + measure + compare
python -m produce_sizer calibrate "data/synthetic/calib/*.png" -o camera.json
python -m produce_sizer measure data/synthetic/scenes --camera camera.json --profile tomato -o outputs/
python -m pytest -q tests                                 # 6 tests, ~20 s
```

`data/` and `outputs/` are git-ignored.

### Using it on real photos

```bash
# 1) print a reference marker at 100 % scale, then measure its black square with a ruler
python -m produce_sizer marker --mm 50 -o marker.png

# 2) calibrate once per phone/camera *and zoom setting* (inner corners of the board, e.g. 9x6)
python -m produce_sizer calibrate "calib/*.jpg" --pattern 9x6 --square-mm 25 -o camera.json

# 3) measure a photo or a whole folder
python -m produce_sizer measure photos/ --camera camera.json --marker-mm 49.8 --profile tomato -o outputs/

#    ...or use a bank/ID card as the reference (click its 4 corners)
python -m produce_sizer measure photo.jpg --camera camera.json --card --click -o outputs/

#    ...or a ruler: pixel positions of two ticks and the distance between them in mm
#    (scale only, so straight-down photos only)
python -m produce_sizer measure photo.jpg --scale-line 120,900,1480,905,170 -o outputs/

# 4) (stretch) label outputs/measurements.csv's `label` column by hand, then
python -m produce_sizer train-grader outputs/measurements.csv -o grader.json
python -m produce_sizer measure photos/ --camera camera.json --grader grader.json -o outputs/
```

For each photo, `measure` writes `<name>_annotated.jpg`, `<name>_topdown.jpg` and `<name>.json`. It also writes one `measurements.csv` with a row per item.

## Data and licences

There are no public photos of produce next to an ArUco marker. The closest openly licensed match is a series on Wikimedia Commons of tomatoes on a plate with a centimetre ruler, by Frank C. Müller (CC BY-SA 4.0).

* `samples/roma_tomatoes_ruler.jpg` is a reduced copy of [Tomatensorte Roma 02 (fcm).jpg](https://commons.wikimedia.org/wiki/File:Tomatensorte_Roma_02_(fcm).jpg), © Frank C. Müller, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0). This copy and `docs/real_roma_tomatoes.jpg`, which is made from it, are under the same licence.
* `python scripts/download_commons_samples.py` fetches 5 photos from that series into `data/real/commons/` (git-ignored) and writes their credits to `CREDITS.json`. Four of them are used below; Wikimedia rate-limited the fifth (Gourmato 03). `docs/real_more_tomatoes.jpg` is made from three of them and is shared under CC BY-SA 4.0.

These photos have no marker and no calibration, and they were shot at an angle. So they use the **scale-only ruler reference** (`--scale-line x1,y1,x2,y2,mm`, the pixel positions of two ruler ticks a known distance apart):

```bash
python -m produce_sizer measure samples/roma_tomatoes_ruler.jpg \
    --scale-line 42,670,932.5,670,170 --split --min-item-mm 40 --profile tomato -o outputs/real
```

![real photo: three Roma tomatoes measured against a ruler](docs/real_roma_tomatoes.jpg)

| Item | Length × width | Ripeness |
|---|---|---|
| back tomato | 74 × 45 mm | red |
| left tomato | 73 × 56 mm | red |
| front tomato | 81 × 55 mm | red |

This is a **qualitative check, not an accuracy test**. There is no caliper ground truth for these tomatoes. Roma tomatoes are typically about 5–8 cm long, so the numbers are plausible but probably high. The photo is tilted (about 40°), the fruit sits on a raised plate further back than the ruler, and a scale-only reference cannot correct perspective. What the photo does test is that the segmentation works on a real photo: Otsu on saturation, three touching tomatoes separated by crease-seeded watershed, and the colour grader calling them all "red". The left/front boundary still leaks a few millimetres.

Three more photos from the same series, measured the same way (each resized to 1000 px wide;
ruler ticks read off the image):

![three more real tomato photos: Campari, Ochsenherz, Gourmato](docs/real_more_tomatoes.jpg)

| Photo | Scale line (px, mm) | Items found | Measured (L × W) | Typical size of the variety |
|---|---|---|---|---|
| Campari | 8,672 → 968,672, 160 mm | 2 of 2 | 41 × 34 and 34 × 30 mm | 35–45 mm cocktail tomato |
| Ochsenherz (beefsteak) | 68,683 → 930,683, 160 mm | 2 of 2 | 80 × 71 and 82 × 71 mm | 80–100 mm |
| Gourmato | 133,410 → 868,410, 170 mm | **failed**: 6 fragments for 3 tomatoes | – | – |

On the plate photos the outlines and sizes are plausible (the Campari outline includes part of the
vine). The fruit sits higher and further back than the ruler, so these sizes are slightly low,
and there is no caliper ground truth. The Gourmato photo is a clear failure: the pink cardboard
tray is almost as saturated as the fruit and the sepals are large, so the saturation threshold
and the watershed split each tomato into pieces. `--grabcut` and `--channel chroma` do not fix it.
A learned segmenter, or a plain background as the capture protocol asks for, would.

## Limitations and next steps

### Assumptions

These are marked "untuned" in the code:
- **Ripeness thresholds** (`grading.py`) for tomato and date stages are starting values from the literature, not fitted to data. They depend on camera and lighting; the learned nearest-centroid grader replaces them once labelled items are available.
- **Size classes** are approximate. Tomato classes are a metric approximation of the USDA minimum-diameter designations. Date classes by length are a placeholder, since commercial date grading depends on variety (often count per kg).
- **Height model `round`** assumes the item's thickness ≈ its width (good for tomatoes and dates lying on their side). For flat items use `--height-model fixed:<mm>` or `none`.
- **Volume** assumes an ellipsoid of revolution about the long axis.
- **White balance** assumes the marker's printed margin is white paper.

- Off-axis items (> 20°) are over-estimated along the radial direction. An exact cone-tangent (sphere/ellipsoid) silhouette model would fix this.
- Otsu assumes a plain, contrasting background. Busy backgrounds need GrabCut seeds or a learned segmenter.
- Metric accuracy is measured on synthetic scenes only. The four real photos are tilted, have a ruler instead of a marker and no caliper ground truth, so they check segmentation and grading, not size accuracy.
- Saturation-based segmentation fails when the background is as colourful as the fruit (the Gourmato tray).
- One view cannot see thickness. A second, side view (or a known item height) would give true 3-D volume.

## Project layout

```
produce-sizer/
├── produce_sizer/
│   ├── calibration.py   # chessboard calibration, CameraModel (JSON)
│   ├── reference.py     # ArUco / card detection, PnP pose, image→plane homography
│   ├── segmentation.py  # Otsu (auto channel), morphology, crease/distance watershed split, GrabCut
│   ├── measure.py       # Feret, area, ellipse, volume, parallax correction
│   ├── grading.py       # colour features, ripeness/size rules, nearest-centroid grader
│   ├── pipeline.py      # end-to-end measure_photo() + drawing
│   ├── synthetic.py     # ray-traced synthetic dataset with ground truth
│   └── cli.py           # marker | calibrate | measure | synth | evaluate | train-grader
├── scripts/download_commons_samples.py  # real CC BY-SA photos from Wikimedia Commons
├── samples/roma_tomatoes_ruler.jpg      # one real sample (CC BY-SA 4.0, see above)
├── tests/test_sizer.py
├── docs/
└── requirements.txt
```
