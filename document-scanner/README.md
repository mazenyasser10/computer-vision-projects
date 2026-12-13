# Automatic Document & ID Scanner

CSE381 Computer Vision, Project 1 (Tier 1). Turns a phone photo of a page or ID
card taken at an angle into a flat, rectified "scan", using only classical
computer vision (no deep learning). Includes the brief's stretch goal:
click-free corner detection by **Hough-line intersection** and **batch
processing of a folder into a searchable PDF** (OCR text layer, English and
Arabic).

![page pipeline](examples/pipeline_page.jpg)
![ID card pipeline](examples/pipeline_id.jpg)

![real photo pipeline](examples/pipeline_smartdoc.jpg)

*Top two rows: synthetic inputs (input, edge map, corners, rectified,
enhanced). Bottom: a real phone photo from the SmartDoc 2015 dataset
(Burie et al., ICDAR 2015, CC BY 4.0). See [Data](#data).*

## Pipeline

| Step | What it does | Where |
|------|--------------|-------|
| 1. Edges | Downscale to 800 px, morphological close (erases text so the page is one blob), Gaussian blur, Canny with thresholds set from a high percentile of the Sobel gradient magnitude (so a white page's faint border on a light desk survives). Canny also runs on the Lab *a/b* colour channels, which catches borders that differ in hue but not brightness. If nothing is found, everything is retried once with more sensitive thresholds. | `docscan/detect.py: edge_map` |
| 2a. Corners, contour | `findContours` → `approxPolyDP` → keep convex quadrilaterals with sane angles, scored by how much of their perimeter lies on edges × √area. Sub-pixel refinement with `cornerSubPix`. | `detect_contour` |
| 2b. Corners, Hough (stretch) | `HoughLines` → merge duplicates → k-means on the doubled line angle splits lines into two families → every pair × pair of lines is intersected into a candidate quad → same scoring, plus every side must be ≥50 % backed by edges and at least 3 of the 4 corners must have edges on both sides next to them (rejects quads that grow onto a table edge or a pen; one corner may still be hidden by a thumb). Works when a corner is hidden by a thumb or a contour is broken. | `detect_hough` |
| 2c. `auto` | Accept a contour quad whose 4 sides are all well backed by edges, otherwise run Hough too and keep the better score. | `detect_corners` |
| 3. Homography | Corners ordered TL, TR, BR, BL (angle sort, safe at 45°). H from a hand-written **normalized DLT** (Hartley normalization + SVD), checked against `cv2.getPerspectiveTransform` in the tests. | `docscan/geometry.py` |
| 4. Output size | **True aspect ratio from the perspective** (Zhang & He 2007, whiteboard scanning): recovers the focal length from the 4 corners, then the real width/height ratio, so a tilted A4 page comes out as A4, not squashed. Can be forced with `--aspect a4/letter/id/<ratio>`. | `estimate_aspect` |
| 5. Warp | `warpPerspective` with bicubic interpolation. | `rectify` |
| 6. Enhance | `bw`: divide by an estimated background (removes shadows and lighting gradients), then **adaptive Gaussian threshold** + median filter. `gray`: same without thresholding. `color`: white balance + CLAHE on lightness (for ID cards and pages with figures). | `docscan/enhance.py` |
| 7. PDF (stretch) | Each page goes through Tesseract → one-page PDF with invisible text layer; pages are merged with `pypdf`. Without Tesseract it writes an image-only PDF. | `docscan/pdf_export.py` |

## Results

*Success* = every corner within 2 % of the image diagonal (~44 px at
1920×1080, ~30 px at 1200×900). Corner error is in pixels at full resolution.

### Real phone photos (SmartDoc 2015)

897 frames (every 30th frame of all 150 clips) of 30 printed A4 documents,
filmed hand-held with a Nexus 7 at 1920×1080 over 5 backgrounds. Reproduce
with `python data_tools/get_smartdoc.py` then `python evaluate.py data/smartdoc`.

| Method | Detected | Success | Median corner error | Time / image |
|--------|---------:|--------:|--------------------:|-------------:|
| contour | 61 % | 60 % | 3.1 px | 18 ms |
| hough | 89 % | 83 % | 3.5 px | 168 ms |
| **auto** | **90 %** | **83 %** | **3.4 px** | 118 ms |

| Background (auto) | What it looks like | Success |
|---|---|---:|
| 01 | page on a wooden table, table edge in view | 100 % |
| 02 | white page on a light-grey round table | 99 % |
| 03 | page on a light desk, desk edge in view | 100 % |
| 04 | white page on white desk, often blurry | 66 % |
| 05 | cluttered desk: mug, mouse, cable, pens *lying on* the page | 0 % |

The real photos changed the code. The first version (tuned only on synthetic
data) scored **57 %** here. Three fixes, each found by looking at failures:
gradient-percentile Canny thresholds (white-on-light pages, 02/04), the
"3 corners must be backed" rule (Hough quads that grew onto the table edge,
01), and the sensitive retry (faint borders next to strong clutter).

### Synthetic

200 generated photos (seed 42; 132 pages, 68 ID cards):

| Method | Detected | Success | Median corner error |
|--------|---------:|--------:|--------------------:|
| contour | 19 % | 18 % | 0.4 px |
| hough | 98 % | 92 % | 1.8 px |
| **auto** | **98 %** | **90 %** | **1.7 px** |

By subset (auto): pages 94 %, ID cards 84 %. No real ID-card photos are in
the benchmark yet (see [Data](#data)), so the ID numbers are synthetic only.

Aspect-ratio recovery is exact on clean corners (tests check < 0.1 %); with
~2.5 px of corner noise its median error is ~1 % versus ~5 % for measuring
side lengths, so it is clamped to ±35 % of the measured ratio as a safety net.

### Known failure cases
- Objects lying on top of the page (SmartDoc background 05): pens, a cable
  and a highlighter cut every side, so no side has enough edge support. A
  classical detector would need line-segment grouping or a learned model here.
- White page on a white desk with motion blur (background 04).
- ID card whose coloured header almost matches the background colour: the
  header edge is invisible, so the detector returns the card minus its header.
- Pages that are curled or folded: a homography only flattens planar surfaces.

## How to run

### Setup

```bash
cd document-scanner
pip install -r requirements.txt
# for the searchable PDF, install the Tesseract binary too (see requirements.txt)
```

### Usage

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
python data_tools/get_smartdoc.py          # real photos, ~1 GB streamed, ~50 MB kept
python evaluate.py data/smartdoc
python make_synthetic.py --n 50 --out data/synthetic
python scan.py data/synthetic/images --pdf outputs/synthetic.pdf --debug
python evaluate.py data/synthetic
pytest -q tests
```

## Data and licences

No dataset is committed (see the root `.gitignore`); the scripts below
download or generate them into `data/`.

**Real, from the internet: SmartDoc 2015 Challenge 1**
(`data_tools/get_smartdoc.py`). Real hand-held phone-camera frames of 30
printed A4 documents (datasheets, letters, magazines, papers, patents, tax
forms) on 5 backgrounds, with the 4 page corners annotated in every frame.

- Source: <https://github.com/jchazalon/smartdoc15-ch1-dataset> (release
  v2.0.0, `frames.tar.gz`, ~1 GB; the script streams it and keeps every Nth
  frame, ~900 images / ~50 MB at the default N=30).
- Licence: **CC BY 4.0**. Cite: J.-C. Burie, J. Chazalon, M. Coustaty,
  S. Eskenazi, M. M. Luqman, M. Mehri, N. Nayef, J.-M. Ogier, S. Prum,
  M. Rusiñol, "ICDAR2015 Competition on Smartphone Document Capture and OCR
  (SmartDoc)", ICDAR 2015. The script copies the dataset's `LICENCE` file
  next to the images.
- `examples/pipeline_smartdoc.jpg` in this repo is made from one of these
  frames, under the same licence.

ID cards: the public real ID-card datasets (MIDV-500 / MIDV-2020) are hosted
on FTP servers that could not be reached when this was built, and they
carry their own licence terms, so they are not wired in. Your own mock-card
photos (below) fill that gap.

**Synthetic** (`make_synthetic.py`, `docscan/synth.py`): an A4 page with
text/tables or a fake ID-1 student card with rounded corners, projected by a
**pinhole camera model** (random tilt up to 30°, in-plane rotation ±25°,
phone-like focal length) onto wood / fabric / solid / cluttered backgrounds,
with a drop shadow, a lighting gradient, a soft shadow blob, sometimes a thumb
over a card corner, blur, noise and JPEG compression. Ground-truth corners are
saved in `labels.json`. All card content is fake.

## What to capture yourself

The brief asks for 30–50
self-captured images, and SmartDoc has no Arabic pages and no ID cards.
Suggested set of ~48, phone camera, normal resolution:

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

## Limitations and next steps

- Capture and label your own photo set (Arabic pages, ID cards); report
  numbers on it.
- Background 05 (objects lying on the page): try LSD line segments with
  gap-tolerant grouping instead of full-line Hough.
- Add OCR accuracy (character error rate) of rectified vs. unrectified photos
  as a downstream metric.
- Live webcam mode with temporal smoothing of the corners.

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
├── data_tools/
│   └── get_smartdoc.py  # download real SmartDoc 2015 photos + corner labels
├── tests/               # pytest
└── examples/            # README figures (generated)
```

## References

- Hartley & Zisserman, *Multiple View Geometry*, 2nd ed., ch. 4 (normalized DLT).
- Z. Zhang, L. He, "Whiteboard scanning and image enhancement", *Digital Signal Processing* 17(2), 2007.
- OpenCV docs: Canny, findContours, approxPolyDP, HoughLines, warpPerspective, adaptiveThreshold.
