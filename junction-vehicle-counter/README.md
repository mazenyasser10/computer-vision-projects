# Cairo Junction Vehicle Counter & Classifier

CSE381 capstone catalogue, **project 16**. From one fixed camera over a junction, count the
vehicles that cross virtual lines on each approach and tell cars, buses, trucks and motorcycles
apart, with a per-line, per-direction, per-class tally. Stretch goal: a rough speed for each
vehicle from its displacement on a calibrated ground plane.

Classical detection (MOG2 background subtraction + morphology) finds and tracks the vehicles; a
transfer-learned CNN (ImageNet MobileNetV3, fine-tuned on a few hundred labelled crops) names them.

![Real overhead clip with tracks, counting line and tallies](docs/intel_car_frame210.jpg)
*Frame 210 of Intel's `car-detection.mp4` (CC BY 4.0, Intel Corporation), overlay added by this
project. Both cars are found and tracked. The silver car has just been counted going down; the
CNN calls it a motorcycle, which is the domain-gap problem discussed under [Results](#results).*

## Pipeline

```
frame ─► gain-normalise ─► MOG2 ─► drop shadows ─► open/close/dilate ─► contours ─► blobs
                                                                                  │
         per-class tallies ◄── line crossing ◄── tracker (IoU + centroid, crops) ◄┘
                 ▲                                      │
                 └──────── CNN on the track's 5 largest crops (softmax averaged)
```

| Stage | What it does | Code |
|---|---|---|
| Gain normalisation | Each frame is scaled so its median grey is 128. Cameras re-expose when a big white bus or a dark lorry fills the view; without this the whole road turns "foreground" (seen on the Intel clip at frame 340). | `detector.py` |
| Background model | OpenCV MOG2 (history 500, varThreshold 32) on a blurred frame. Shadow pixels (value 127) are thrown away. If more than 60% of the frame still changes at once (a camera bump or a cut), the model is restarted rather than reporting one giant blob. | `detector.py` |
| Morphological cleanup | Opening (3 px) removes speckle, closing (15 px) fills windscreens and roofs that look like the road, dilation joins the pieces of one vehicle. Contours are filtered by area and aspect ratio. | `detector.py` |
| Tracking | Greedy matching on IoU with a constant-velocity prediction, falling back to centroid distance, so a track survives a few missed frames. Each track keeps its centroid history and its 5 largest crops. | `tracker.py` |
| Line crossing | Any number of named line segments (one per approach). A track is counted once per line when the segment between two of its consecutive centroids crosses the line; which side it ends on gives the direction (`+` / `-`). | `counter.py` |
| Classification | Crops are letterboxed (a bus squashed into a square looks like a car) and run through the fine-tuned MobileNetV3; the softmax of all kept crops is averaged. The label is given at the crossing and refined when the track ends. Without a checkpoint, a size/elongation baseline is used. | `classifier.py` |
| Transfer learning | ImageNet MobileNetV3-Large from timm. Stage 1: backbone frozen (BatchNorm statistics frozen too), train the new 4-way head. Stage 2: unfreeze the last 3 blocks at a 10× lower learning rate. Class-balanced loss, CCTV-style augmentation (down/up-sampling, brightness, blur, no vertical flips). | `train.py` |
| **Stretch**: speed | A homography from ≥4 image points with known road positions (metres) maps each blob's bottom-centre (where it touches the road) to the ground; speed is a least-squares fit of position over the last 10 frames. | `speed.py` |
| Evaluation | Predicted and true crossings are matched one-to-one on the same line and direction within 15 frames; reports recall, precision, count error and class accuracy on matched events. | `evaluate.py` |

## Results

### Counting: synthetic junction with exact ground truth

Real footage doesn't come with every crossing labelled, so `synthetic.py` renders a top-down
four-way junction (640×480 @ 25 fps) with traffic lights, queues, soft shadows, sensor noise and a
slow lighting drift, and logs every true crossing. Three 60-second runs (different seeds), four
counting lines, size-based classifier:

| Seed | True crossings | Counted | Recall | Precision | Count error | Class acc. (matched) | Speed error (median) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 116 | 105 | 87.1% | 96.2% | −9.5% | 96.0% | 0.8% |
| 1 | 113 | 109 | 92.0% | 95.4% | −3.5% | 96.2% | 0.9% |
| 2 | 123 | 110 | 83.7% | 93.6% | −10.6% | 98.1% | 0.8% |

![Synthetic junction](docs/synthetic_frame700.jpg)

* The counter **undercounts by ~8%**. Almost all misses are vehicles that follow each other
  closely (a queue discharging at a green light): their blobs merge into one, so one track
  crosses for two vehicles. This is the main weakness of any background-subtraction counter, and
  Cairo traffic will make it worse. Lines placed where traffic flows freely (not where queues
  form) help; splitting over-long blobs is the next thing to try.
* Speed error looks tiny only because the synthetic camera is exactly top-down with a known
  scale. On real footage expect ±15–20% at best (blob bottom jitters, shadows stretch the blob).

### Counting: real overhead clip

Intel `car-detection.mp4` (30 s, 768×432, 12.5 fps), one line across the middle,
`configs/intel_car_detection.json`. Ground truth counted by eye from a contact sheet: **4 cars,
2 up and 2 down. The counter gets 4 of 4, all in the right direction, at the right moments**
(frames 78, 206, 213, 332). Before gain normalisation was added it counted a 5th, phantom vehicle
when the camera re-exposed at frame 340.

### Classification: transfer learning vs. training from scratch

800 Open Images crops (200 per class; 560 train / 120 val / 120 test, split by photo):

| Model | Val acc. | Test acc. | bus | car | motorcycle | truck |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV3, ImageNet-pretrained, fine-tuned** | 82.5% | **80.8%** | 76.7% | 86.7% | 86.7% | 73.3% |
| Same network trained from scratch | 51.7% | 49.2% | 70.0% | 36.7% | 76.7% | 13.3% |

<img src="docs/confusion_test.png" width="360" alt="Test confusion matrix">

With only a few hundred labelled crops, pretraining is worth ~30 points. Most remaining errors
are truck↔car: Open Images labels pickups as trucks, and many of those look like cars.

**Domain gap (marked as the main open problem).** On the Intel clip, the same model labels 2 of
the 4 cars correctly and calls the other 2 motorcycles. Open Images photos are taken from street
level; a junction camera looks down at roofs. The fix is local data: run `harvest` on your own
footage, sort the crops into class folders (an hour of work for a few hundred crops) and retrain
with both datasets (see below).

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 13 tests, ~15 s

# Data (nothing here is committed; see "Data and licences")
python scripts/download_videos.py                     # ~9 MB  -> data/videos/
python scripts/download_openimages_crops.py           # ~160 MB of annotation CSVs + 800 crops -> data/openimages/
python scripts/download_backbone.py                   # 22 MB  -> data/weights/

# Train the classifier (a few minutes on a laptop CPU)
python -m junction_counter train --data data/openimages/crops \
    --backbone-weights data/weights/mobilenetv3_large_100_ra-f55367f5.pth --out runs/classifier

# Count + classify a video: writes annotated.mp4, events.csv, summary.json
python -m junction_counter run data/videos/car-detection.mp4 \
    --scene configs/intel_car_detection.json --classifier runs/classifier/vehicle_classifier.pt \
    --out outputs/intel_car

# Synthetic benchmark (the table above)
python -m junction_counter synth-eval --seeds 3 --video outputs/synthetic.mp4 --out outputs/synth_eval.json
```

### Your own junction

1. Write a scene file (copy `configs/cairo_junction_template.json`): one line per approach, an
   optional ROI polygon (ignore pavements, trees, billboards), and four road points measured in
   metres for speed.
2. `python -m junction_counter preview video.mp4 --scene my_scene.json --out preview.jpg` and
   check the lines land where you want.
3. `python -m junction_counter run video.mp4 --scene my_scene.json --classifier ... --snapshot 500`
   writes the annotated frame and the MOG2 mask for frame 500; tune `min_area`,
   `close_ksize` and `var_threshold` until each vehicle is one blob.
4. `python -m junction_counter harvest video.mp4 --scene my_scene.json --out data/harvest/unlabelled`
   saves one crop per tracked vehicle. Sort them into `data/cairo/{train,val,test}/{bus,car,motorcycle,truck}/`
   and retrain with `--data data/openimages/crops data/cairo` (roots are merged).

## Data and licences

| What | Licence | How it is used |
|---|---|---|
| [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos): `car-detection.mp4`, `person-bicycle-car-detection.mp4` | CC BY 4.0, © Intel Corporation | Real test footage. Downloaded by `scripts/download_videos.py` (pinned commit, SHA-256 checked). One annotated frame is in `docs/`. |
| [Open Images V5](https://storage.googleapis.com/openimages/web/index.html) boxes for Bus, Car, Motorcycle, Truck (validation + test splits) | Annotations CC BY 4.0 (Google); photos CC BY 2.0 (their Flickr authors) | Classifier training crops. `scripts/download_openimages_crops.py` picks 200 photos per class with a fixed seed, crops the largest non-truncated box, and writes `attribution.csv` with every photo's author, licence and Flickr page. |
| MobileNetV3-Large ImageNet weights (`mobilenetv3_large_100_ra-f55367f5.pth`) | timm release asset (code Apache-2.0); trained on ImageNet, whose terms limit use to research/education | Transfer-learning starting point. `scripts/download_backbone.py`. |
| Synthetic junction | generated by this repo | Ground truth for counting and speed. |

Not used, but worth knowing: the [Bellevue Traffic Video Dataset](https://github.com/City-of-Bellevue/TrafficVideoDataset)
has 101 h of real junction footage from five pole-mounted cameras (research use; Google Drive
download), a good next step for evaluating on real junction views.

## What to capture yourself

The real goal is a Cairo junction, and no open dataset has Cairo traffic. What would make the
project:

* **Where**: a footbridge, a balcony or a rooftop over a busy junction or a wide street with
  several lanes (e.g. a Nasr City or Heliopolis junction, a Ring Road approach, a street in
  Dokki or Mohandessin). Higher is better: 2nd floor or above, looking down at 30–60°, so
  vehicles overlap less.
* **Camera**: phone on a tripod or clamped to a railing. It must not move at all (MOG2 learns
  every pixel). 1080p, 25 or 30 fps, auto-exposure **locked** if the phone allows it.
* **How much**: 3–5 clips of 5–10 minutes: morning rush, midday, after sunset (street lights),
  and if possible one with a queue at a light.
* **For speed**: measure or look up (Google Maps) 4 points on the road surface: lane-marking
  corners, a zebra crossing, kerb corners. Note them in metres.
* **For classes**: Cairo has vehicles the four classes don't cover well: **microbuses**,
  **tuk-tuks**, pickups (*naql*). *Guess, needs a decision:* add `microbus` and `tuktuk` as
  classes once there are ~100 harvested crops of each.
* **Ground truth**: for one 5-minute clip, count by hand (tally sheet per approach) to report
  real accuracy.

## Limitations and next steps

* Merged blobs (queues, side-by-side vehicles) cause undercounting; try splitting blobs longer
  than the longest expected vehicle, or a watershed on the distance transform.
* A vehicle that stops long enough is absorbed into the background (MOG2 history), and its track
  ends. Lines just past the stop line are safer than lines in the queue.
* MOG2 also detects pedestrians, cyclists and animals; `min_area` and the classifier (which has
  no "other" class yet) only partly filter them. An `other` class from harvested crops would help.
* Night footage: headlights make big moving blobs and reflections; not tested.

## Project layout

```
junction-vehicle-counter/
├── junction_counter/
│   ├── detector.py      MOG2 + morphology + gain normalisation
│   ├── tracker.py       IoU/centroid tracker, keeps crops
│   ├── counter.py       counting lines, tallies, events
│   ├── classifier.py    CNN wrapper, letterbox preprocessing, size baseline
│   ├── train.py         two-stage transfer learning
│   ├── speed.py         ground-plane homography, speed
│   ├── pipeline.py      end-to-end runner, drawing, outputs
│   ├── synthetic.py     synthetic junction with ground truth
│   ├── evaluate.py      event matching and scores
│   └── __main__.py      CLI: run / preview / harvest / synth-eval / train
├── configs/             scene files (Intel clip, Cairo template)
├── scripts/             data, video and weight downloaders
├── docs/                README figures and metrics
└── tests/
```
