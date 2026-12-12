# Automatic Document & ID Scanner

CSE381 Computer Vision, Project 1 (Tier 1). Turns a phone photo of a page or ID
card taken at an angle into a flat, rectified "scan", using only classical
computer vision (no deep learning). Includes the brief's stretch goal:
click-free corner detection by **Hough-line intersection** and **batch
processing of a folder into a searchable PDF** (OCR text layer, English and
Arabic).

![page pipeline](examples/pipeline_page.jpg)
![ID card pipeline](examples/pipeline_id.jpg)

*Left to right: input photo, edge map, detected corners, rectified, enhanced
(`bw` for the page, `color` for the card). Both inputs are synthetic; see
[Data](#data).*

## Pipeline

| Step | What it does | Where |
|------|--------------|-------|
| 1. Edges | Downscale to 800 px, morphological close (erases text so the page is one blob), Gaussian blur, Canny with thresholds from the median intensity. Canny also runs on the Lab *a/b* colour channels, which catches borders that differ in hue but not brightness. | `docscan/detect.py: edge_map` |
| 2a. Corners, contour | `findContours` → `approxPolyDP` → keep convex quadrilaterals with sane angles, scored by how much of their perimeter lies on edges × √area. Sub-pixel refinement with `cornerSubPix`. | `detect_contour` |
| 2b. Corners, Hough (stretch) | `HoughLines` → merge duplicates → k-means on the doubled line angle splits lines into two families → every pair × pair of lines is intersected into a candidate quad → same scoring, plus every side must be ≥30 % backed by edges (rejects quads built from desk edges or pens). Works when a corner is hidden by a thumb or a contour is broken. | `detect_hough` |
| 2c. `auto` | Accept a confident contour result, otherwise run Hough too and keep the better score. | `detect_corners` |
| 3. Homography | Corners ordered TL, TR, BR, BL (angle sort, safe at 45°). H from a hand-written **normalized DLT** (Hartley normalization + SVD), checked against `cv2.getPerspectiveTransform` in the tests. | `docscan/geometry.py` |
| 4. Output size | **True aspect ratio from the perspective** (Zhang & He 2007, whiteboard scanning): recovers the focal length from the 4 corners, then the real width/height ratio, so a tilted A4 page comes out as A4, not squashed. Can be forced with `--aspect a4/letter/id/<ratio>`. | `estimate_aspect` |
| 5. Warp | `warpPerspective` with bicubic interpolation. | `rectify` |
| 6. Enhance | `bw`: divide by an estimated background (removes shadows and lighting gradients), then **adaptive Gaussian threshold** + median filter. `gray`: same without thresholding. `color`: white balance + CLAHE on lightness (for ID cards and pages with figures). | `docscan/enhance.py` |
| 7. PDF (stretch) | Each page goes through Tesseract → one-page PDF with invisible text layer; pages are merged with `pypdf`. Without Tesseract it writes an image-only PDF. | `docscan/pdf_export.py` |

## Setup

```bash
cd document-scanner
pip install -r requirements.txt
# for the searchable PDF, install the Tesseract binary too (see requirements.txt)
```

## Usage

```bash
python scan.py photo.jpg                                # -> outputs/photo_scan.png
python scan.py photos/ --pdf outputs/notes.pdf --lang eng+ara   # batch -> searchable PDF
python scan.py card.jpg --mode color --aspect id        # ID card: keep colours, force 85.6x54 mm
python scan.py photo.jpg --method hough --debug         # save edges / quad / warp in outputs/debug/
python scan.py photo.jpg --manual                       # click 4 corners if detection fails
python scan.py photo.jpg --corners "112,80 900,95 940,1210 70,1180"
```

Try it without any photos:

```bash
python scan.py examples/sample_page.jpg --debug
python scan.py examples/sample_id.jpg --mode color --aspect id
python make_synthetic.py --n 50 --out data/synthetic
python scan.py data/synthetic/images --pdf outputs/synthetic.pdf --debug
python evaluate.py data/synthetic
pytest -q tests
```

## Results (synthetic)

`python evaluate.py` on 200 synthetic photos (seed 42, not used for tuning;
132 pages, 68 ID cards). *Success* = every corner within 2 % of the image
diagonal (~30 px at 1200×900).

| Method | Detected | Success | Median corner error | Time / image |
|--------|---------:|--------:|--------------------:|-------------:|
| contour | 53 % | 52 % | 0.4 px | 8 ms |
| hough | 98 % | 92 % | 1.8 px | 25 ms |
| **auto** | **98 %** | **92 %** | **1.4 px** | 29 ms |

By subset (auto): pages 97 % success, ID cards 84 %. The contour method is
very precise when it fires, but misses most ID cards (rounded corners, thumbs,
coloured headers); the Hough stretch goal is what makes the scanner usable.

Aspect-ratio recovery is exact on clean corners (tests check < 0.1 %); with
~2.5 px of corner noise its median error is ~1 % versus ~5 % for measuring
side lengths, so it is clamped to ±35 % of the measured ratio as a safety net.

**These numbers are on synthetic data and will be lower on real photos.** The
real-photo evaluation is the main to-do below.

### Known failure cases
- ID card whose coloured header almost matches the background colour: the
  header edge is invisible, so the detector returns the card minus its header.
- White page on a white or very light desk (weak contrast everywhere).
- Pages that are curled or folded: a homography only flattens planar surfaces.

## Data

No dataset is committed (see the root `.gitignore`).

**Synthetic** (`make_synthetic.py`, `docscan/synth.py`): an A4 page with
text/tables or a fake ID-1 student card with rounded corners, projected by a
**pinhole camera model** (random tilt up to 30°, in-plane rotation ±25°,
phone-like focal length) onto wood / fabric / solid / cluttered backgrounds,
with a drop shadow, a lighting gradient, a soft shadow blob, sometimes a thumb
over a card corner, blur, noise and JPEG compression. Ground-truth corners are
saved in `labels.json`. All card content is fake.

**Real photos to capture (for Mazen).** The brief asks for 30–50 self-captured
images. Suggested set of ~48, phone camera, normal resolution:

| # | What | Variations |
|---|------|------------|
| 12 | Printed A4 pages (lecture notes, at least 4 in Arabic) | straight-on, 20°, 40° tilt; portrait and landscape framing |
| 8 | Handwritten notebook pages | include 2 slightly curled pages (expected failure case) |
| 10 | ID-type cards: **use a non-sensitive card** (expired card, library/club card, or a printed mock-up), not a real national ID | held in hand with thumb on a corner, on a desk, on a busy background |
| 6 | Low-contrast | white page on white desk, beige page on wooden table |
| 6 | Bad lighting | phone shadow across the page, warm lamp at night, strong window light from one side |
| 6 | Clutter | page with a pen, phone, other papers partly in frame |

Put them in `data/real/images/`, then label the true corners once and
benchmark:

```bash
python label_corners.py data/real              # click 4 corners per photo (resumable)
python evaluate.py data/real --csv outputs/real_results.csv
python scan.py data/real/images --pdf outputs/real.pdf --lang eng+ara --debug
```

Do not commit the photos if they show personal information.

## Project layout

```
document-scanner/
├── docscan/
│   ├── detect.py        # edges, contour + Hough corner detectors, scoring
│   ├── geometry.py      # corner ordering, DLT homography, aspect estimation, warp
│   ├── enhance.py       # bw / gray / color clean-up
│   ├── pdf_export.py    # (searchable) PDF writer
│   └── synth.py         # synthetic photo generator
├── scan.py              # CLI: image or folder -> scans (+ PDF)
├── make_synthetic.py    # build a labelled synthetic set
├── label_corners.py     # click-to-label tool for real photos
├── evaluate.py          # corner-accuracy benchmark
├── tests/               # pytest
└── examples/            # README figures (generated)
```

## To do / next steps
- Capture and label the real photo set; report real-photo numbers and tune
  Canny / Hough thresholds on it.
- Add OCR accuracy (character error rate) of rectified vs. unrectified photos
  as a downstream metric.
- Live webcam mode with temporal smoothing of the corners.

## References
- Hartley & Zisserman, *Multiple View Geometry*, 2nd ed., ch. 4 (normalized DLT).
- Z. Zhang, L. He, "Whiteboard scanning and image enhancement", *Digital Signal Processing* 17(2), 2007.
- OpenCV docs: Canny, findContours, approxPolyDP, HoughLines, warpPerspective, adaptiveThreshold.
