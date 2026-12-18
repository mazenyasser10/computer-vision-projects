# Computer Vision Projects

Eighteen computer vision projects built for **CSE381 Computer Vision** (capstone catalog). Each one is a self-contained Python project in its own folder, with its own README, dependencies, data scripts and tests.

## Projects

| # | Project | What it does |
|---|---------|--------------|
| 1 | [Document & ID scanner](document-scanner/) | Turns a phone photo of a page or ID card into a flat, clean scan (Canny/Hough corners, homography, adaptive threshold) and exports batches to a searchable PDF. |
| 2 | [Ring-Road lane detector](ring-road-lane-detector/) | Classical lane and vehicle-edge detector for dashcam footage with a lane-departure warning (Canny, Hough, temporal smoothing). |
| 3 | [Panorama stitcher](panorama-stitcher/) | Stitches N landmark or campus photos into a panorama (SIFT/ORB, RANSAC homography, multi-band blending, automatic image ordering). |
| 4 | [Egyptian coin counter](egyptian-coin-counter/) | Counts and sorts Egyptian coins in one overhead photo (HoughCircles, marker calibration, colour check) and totals their value, converts it to USD/EUR, and includes a timed "count your change" game against the counter (double-click `play_change_game.bat` to play). |
| 5 | [Bubble-sheet grader](bubble-sheet-grader/) | Grades multiple-choice bubble sheets from phone photos: homography, bubble reading, scoring, item analysis and a review queue for unclear marks. |
| 6 | [Court tactical view](court-tactical-view/) | Finds basketball/futsal court lines, fits a metric court template by homography and warps the view to a top-down tactical board with player positions; tracks a possession from a fixed camera and draws team heatmaps, movement trails and a pass map. |
| 7 | [Parking occupancy counter](parking-occupancy-counter/) | Counts free and occupied bays from one fixed camera (edge density, MOG2, empty-lot difference, temporal smoothing) and charts occupancy over a day. |
| 8 | [Produce sizer](produce-sizer/) | Measures fruit and vegetable size from one calibrated photo with an ArUco reference, and grades ripeness by colour. |
| 9 | [Pilgrim ID & tag rectifier](pilgrim-id-tag-rectifier/) | Rectifies and relights photos of ID cards and luggage tags taken in harsh sun (homography, white balance, shading correction, CLAHE), then reads them with Tesseract. |
| 10 | [HDR desert fusion](hdr-desert-fusion/) | Merges 3–5 exposure brackets into an HDR radiance map and tone maps it, with alignment, camera-curve recovery and ghost removal. |
| 11 | [Build-Your-Own ISP](isp-demo/) | Streamlit app that steps through black level, demosaic, white balance, colour correction and gamma on simulated and real Bayer RAW, compared with the camera's JPEG. |
| 12 | [AR exhibit guide](ar-exhibit-guide/) | Marker-based AR for museum and campus exhibits: ArUco and image-target detection, solvePnP pose and info cards anchored to the marker. |
| 13 | [Leaf-disease classifier](leaf-disease-classifier/) | Tomato leaf-disease classifier: colour/texture baseline vs. transfer-learned MobileNetV3, tested on PlantVillage and real web photos, plus a bilingual (Arabic/English) farmer report with a severity score and sourced treatment tips. |
| 14 | [Arabic OCR](arabic-ocr/) | Arabic handwritten character classifier (AHCD/Hijja CNN) with classical segmentation and a right-to-left word reader. |
| 15 | [Deepfake frame detector](deepfake-frame-detector/) | Real vs. manipulated face frames: face crops, transfer-learned CNN, video-level vote, Grad-CAM explanations and a "spot the fake" quiz (you vs the model). |
| 16 | [Junction vehicle counter](junction-vehicle-counter/) | Counts and classifies vehicles crossing virtual lines at a junction (MOG2, tracker, MobileNetV3) with per-class tallies and rough speed. |
| 17 | [Crowd density estimator](crowd-density-estimator/) | Hajj/Umrah crowd density from a classical baseline and a light CNN, with safe / caution / overcrowded heat-maps, a rate-of-increase warning and a live zone dashboard (animated heat-map, crowd motion, zone alarms). |
| 18 | [Medical screening classifier](medical-screening-classifier/) | Pneumonia screening on chest X-rays with a transfer-learned CNN, imbalance-aware metrics and occlusion maps. |

## Getting started

Every project is independent. Use a separate virtual environment per project:

```bash
cd <project-folder>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest            # every project has a tests/ folder
```

Then follow the **How to run** section of that project's README.

## README format

Every project README follows the same structure:

1. Overview and a demo figure
2. **Pipeline**: the stages and the main design choices
3. **Results**: numbers and figures, with the data they were measured on
4. **How to run**: setup, commands and tests
5. **Data and licences**: where every dataset and image comes from, and its licence
6. **Limitations and next steps**
7. **Project layout** (and references where relevant)

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Datasets, model weights and outputs are not committed (see `.gitignore`). Each project has scripts that download its public data.
