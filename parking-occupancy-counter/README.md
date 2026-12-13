# Smart Parking Occupancy Counter

CSE381 capstone catalogue, **project 7** (Tier 2). From one fixed overhead or angled camera,
report which marked parking bays are occupied, and log occupancy over a day.

Classical computer vision only (OpenCV + NumPy): no neural network, no training set, every
decision can be explained per bay.

![PKLot test day with predicted bays](docs/pklot_2012-12-14.jpg)
*Real photo from PKLot (UFPR04 camera, 14 Dec 2012, a held-out test day). Red = occupied,
green = free. Photo: de Almeida et al., PKLot, CC BY 4.0. Overlay added by this project.*

## Pipeline

```
frame ─► (undistort) ─► gain-normalise ─► per-bay cues ─► per-bay decision ─► temporal smoothing ─► count / log / chart
            ▲                                 ▲
   one-time lens calibration       one-time bay ROI definition
   (chessboard, optional)          (click 4 corners per bay, or per row)
```

| Stage | What it does | Code |
|---|---|---|
| Camera calibration | Zhang's chessboard method; every frame is undistorted with precomputed remap tables. Optional, but needed for wide-angle lenses where bay lines bend. | `calibration.py` |
| Bay ROI definition | Click 4 corners per bay, or 4 outer corners of a whole row and split it into N bays through a homography (perspective-correct: far bays come out narrower). Saved as JSON. | `define_bays.py`, `bays.py` |
| Gain normalisation | Each frame is scaled so the median brightness of the area *outside* the bays stays constant, so dawn/noon/dusk isn't read as change. | `detector.py` |
| Cue 1: edge density | Fraction of Canny edge pixels in the bay (after CLAHE + blur). With an empty-lot photo, edges that are already there (paint, kerbs, drains) are masked out. | `detector.py` |
| Cue 2: MOG2 background model | Fraction of foreground pixels. Uses *selective updating*: bays the edge cue says are occupied are frozen, so a parked car is never absorbed into the background, and because the gate is a different cue, a bay can't lock itself "occupied" after the car leaves. Shadows (MOG2 value 127) count as background. | `detector.py` |
| Cue 3: empty-lot difference | Fraction of pixels differing from a photo of the empty lot by > 30 grey levels. A static background model; the best cue for time-lapse snapshots. | `detector.py` |
| Classification | Each cue divided by its threshold; `hybrid` averages edges with refdiff (if an empty-lot photo is given) or MOG2 (if not). Score ≥ 1 means occupied. | `detector.py` |
| Temporal smoothing | Per-bay EMA + hysteresis (on > 0.7, off < 0.3) + minimum hold time, so a car driving down the aisle or a person walking past doesn't flip a bay. | `smoothing.py` |
| **Stretch goal**: day log + chart | CSV row every N seconds (count, rate, which bays), then a two-panel chart: occupancy rate over time and a per-bay timeline. | `occupancy_log.py` |

## Results

Bay-level accuracy, i.e. one sample = one bay in one frame.

| Data | Method | Accuracy | Precision | Recall | Mean count error |
|---|---|---:|---:|---:|---:|
| **PKLot UFPR04, real**, test days 14–16 Dec (36 photos × 28 bays), thresholds fitted on 8–12 Dec only | `refdiff` | **93.1%** | 91.2% | 95.7% | 2.1 bays |
| same | `hybrid` (edges + refdiff) | 88.7% | 92.7% | 84.5% | 2.9 bays |
| same | `mog2` | 79.7% | 83.0% | 75.5% | 4.5 bays |
| same | `edges` | 78.5% | 88.5% | 66.3% | 5.3 bays |
| **Synthetic** day, 1,680 frames × 16 bays | `hybrid` + empty-lot photo | **96.4%** | 95.8% | 94.7% | 0.44 bays |
| same | `hybrid`, no empty-lot photo (edges + MOG2) | 93.9% | 96.0% | 87.8% | 0.75 bays |

What the numbers say:

* On **real** photos the empty-lot difference wins. The edge cue struggles on PKLot because the
  far bays are only ~40 px wide and tree branches overhang several bays. MOG2 is at a
  disadvantage there: PKLot photos are 5–90 minutes apart, so there is nothing to learn a
  per-pixel model from. With real video (many frames a minute) MOG2 and `hybrid` are the ones
  to use, as the synthetic run shows.
* Worst real bays: 22, 15 and 9: partly hidden by the trees in the foreground or very small.
* For context, the PKLot paper itself reports ~99% with texture descriptors (LBP/LPQ) and an
  SVM trained on thousands of labelled bay crops. This project uses no training beyond fitting
  one threshold per cue on 24 photos, so it trades accuracy for needing almost no labels.

![Synthetic day occupancy chart](docs/occupancy_chart_synthetic.png)

*Stretch goal output on the synthetic day: occupancy rate (top) and per-bay timeline (bottom).*

## Data

### Real photos: PKLot (downloaded, not committed)

```bash
python scripts/download_pklot_ufpr04.py            # ~20 MB -> data/pklot_ufpr04/{dev,test,reference}
```

* **What**: 61 photos + XML labels from the UFPR04 camera of
  [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/), 1280×720, 28 labelled
  bays, sunny, cloudy and rainy days, 07:30–21:00.
* **Licence**: CC BY 4.0. Cite: P. R. L. de Almeida, L. S. Oliveira, A. S. Britto Jr.,
  E. J. Silva Jr., A. L. Koerich, *PKLot – A robust dataset for parking lot classification*,
  Expert Systems with Applications 42(11), 2015, doi:10.1016/j.eswa.2015.02.009.
* **Where from**: the official archive is 4.6 GB, so the script pulls this subset from a public
  GitHub mirror, [Kaizenix/TubesFIveclock](https://github.com/Kaizenix/TubesFIveclock) at pinned
  commit `a82939a`, whose maintainers verified every JPG by SHA-256 against the official
  archive and kept the original XML. Our own SHA-256 list is in
  `scripts/pklot_ufpr04_manifest.json` and the script checks it on every download.
* **Split by day**, so thresholds are never fitted on the days they are tested on: `dev` = 8, 11,
  12 Dec (24 photos), `test` = 14, 15, 16 Dec (36), `reference` = 22 Dec 09:40, lot completely
  empty (used as the empty-lot photo).
* Want more? The full PKLot also has the PUCPR and UFPR05 cameras;
  `python -m parking_counter pklot <folder>` works on any lot/camera folder of it.

### Synthetic day (generated, not committed)

`python -m parking_counter synth` draws a 2 × 8 bay lot, warps it to an angled camera view and
plays a compressed day (07:00–21:00, one frame per 30 s): campus-like arrival peaks, random car
colours (dark grey on grey asphalt is the hard case), lighting from dawn to dusk, drifting cloud
shadows, sensor noise and cars driving down the aisle to test the smoothing. It writes exact
per-frame ground truth and an empty-lot photo.

![Synthetic frame](docs/synthetic_frame.jpg)

### What Mazen should capture (for the real campus version)

The brief asks for a fixed-camera clip of a car park over time. Suggested capture plan:

1. **Camera**: phone on a tripod or taped to a window overlooking a campus car park, as high as
   possible (looking down at 30–60° reduces occlusion between cars). Lock exposure/focus if the
   phone allows it. Do not move it for the whole session: the bay polygons are fixed pixels.
2. **Empty-lot photo**: one frame when the lot (or at least most of it) is empty, e.g. early
   morning or Friday. This turns on the `refdiff` cue, the best one in the table above.
3. **Clip over time**: either a time-lapse (one photo every 30–60 s, phone time-lapse mode is
   fine) from morning to evening for the occupancy chart, **and** a few 5–10 minute normal-speed
   videos at busy times to show MOG2 and the smoothing on real cars arriving and leaving.
4. **Chessboard**: 15–20 photos of a printed 9×6 chessboard at different angles, with the same
   phone and zoom, for `calibrate` (only matters for wide-angle lenses).
5. **Labels for evaluation**: for 30–50 frames spread across the day, write a
   `ground_truth.csv` (`frame,timestamp,<bay ids...>` with 1/0), the same layout as
   `per_frame.csv`. Then `fit` on half of the days and `evaluate` on the rest, as done for PKLot.
6. Note the weather and time; check with campus security before filming, and avoid capturing
   readable number plates or faces at high resolution.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 11 unit tests, < 2 s

# --- real data: PKLot -----------------------------------------------------------------
python scripts/download_pklot_ufpr04.py
python -m parking_counter pklot data/pklot_ufpr04/dev  --out data/pk_dev
python -m parking_counter pklot data/pklot_ufpr04/test --out data/pk_test
REF=data/pklot_ufpr04/reference/2012-12-22_09_40_05.jpg
python -m parking_counter fit data/pklot_ufpr04/dev --bays data/pk_dev/bays.json \
       --gt data/pk_dev/ground_truth.csv --empty-reference $REF --out outputs/thresholds.json
python -m parking_counter run data/pklot_ufpr04/test --bays data/pk_test/bays.json \
       --method refdiff --empty-reference $REF --thresholds outputs/thresholds.json \
       --smooth-alpha 1 --min-hold 0 --log-interval 1 --out outputs/pklot --plot
python -m parking_counter evaluate outputs/pklot/per_frame.csv data/pk_test/ground_truth.csv

# --- synthetic day ----------------------------------------------------------------------
python -m parking_counter synth --out data/synthetic           # ~1 min
python -m parking_counter run data/synthetic/parking_day.mp4 --bays data/synthetic/bays.json \
       --empty-reference data/synthetic/empty_lot.png \
       --start-time 2026-12-12T07:00:00 --seconds-per-frame 30 --log-interval 300 \
       --out outputs/synthetic --plot
python -m parking_counter evaluate outputs/synthetic/per_frame.csv data/synthetic/ground_truth.csv

# --- your own camera --------------------------------------------------------------------
python -m parking_counter calibrate "data/chessboard/*.jpg" --out data/camera.json   # optional
python -m parking_counter define-bays data/my_lot.mp4 --out data/my_bays.json         # opens a window
python -m parking_counter run data/my_lot.mp4 --bays data/my_bays.json \
       --calibration data/camera.json --empty-reference data/my_empty.jpg \
       --start-time 2026-12-15T08:00:00 --out outputs/my_lot --plot --show
```

Each run writes to `--out`: `annotated.mp4` (overlay video), `per_frame.csv` (state of every
bay in every frame), `occupancy_log.csv` (one row per `--log-interval` seconds) and, with
`--plot`, `occupancy_chart.png`. `run` takes a video file, a camera index (`0`) or a folder of
images (sorted by the timestamp in the file name when there is one, as in PKLot).

**Snapshots vs video.** For photos minutes apart, turn smoothing off (`--smooth-alpha 1
--min-hold 0`): there is no flicker to smooth and a real change should show at once. For video,
keep the defaults (EMA 0.15, 5-frame hold), and use `--every N` to skip frames on long
recordings.

## Project layout

```
parking-occupancy-counter/
├── parking_counter/
│   ├── __main__.py      CLI: synth, define-bays, calibrate, run, plot, evaluate, fit, pklot
│   ├── bays.py          bay polygons, masks, perspective-correct row subdivision
│   ├── calibration.py   chessboard calibration + undistortion
│   ├── define_bays.py   interactive bay drawing tool
│   ├── detector.py      edge / MOG2 / empty-lot cues, classification, threshold fitting
│   ├── smoothing.py     EMA + hysteresis + min-hold per bay
│   ├── occupancy_log.py CSV logger and occupancy chart (stretch goal)
│   ├── pipeline.py      end-to-end run
│   ├── evaluation.py    accuracy / precision / recall / count error vs ground truth
│   ├── pklot.py         PKLot XML reader and folder preparation
│   ├── sources.py       video / camera / image-folder frame reader with timestamps
│   ├── synthetic.py     synthetic day-long car park clip with ground truth
│   └── viz.py           overlay drawing
├── configs/pklot_ufpr04_thresholds.json   thresholds fitted on PKLot dev days
├── scripts/download_pklot_ufpr04.py       real data download (+ SHA-256 manifest)
├── docs/                                  figures used in this README
└── tests/test_pipeline.py
```

## Limitations and next steps

* Thresholds are per camera. Expect to run `fit` once on 20–30 labelled frames of a new camera.
* Bays hidden behind trees or other cars, and very small far bays, are the main error source.
  Per-bay thresholds, or ignoring bays a site never sees well, are the cheap fixes.
* The empty-lot photo goes stale over weeks (new stains, season). Re-take it, or update it from
  bays that every cue agrees are empty.
* At night, and with wet-asphalt reflections, all three cues are expected to degrade.
* Future work: a trained per-bay classifier (LBP + SVM, or a small CNN on PKLot/CNRPark crops)
  as a comparison point.
