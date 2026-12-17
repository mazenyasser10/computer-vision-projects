# Pilgrim ID & Luggage-Tag Rectifier

CSE381 Computer Vision, capstone catalog **Project 9** (Tier 2).

Turns a phone photo of an ID card or luggage tag, taken at an angle under harsh, uneven
outdoor light (a Hajj/Umrah crowd-logistics scenario), into a flat, evenly lit image that
OCR can read. It is fully classical OpenCV, with no learned models.

![pipeline stages on a synthetic luggage tag](docs/example_synthetic_tag.jpg)

## Pipeline

```
photo ──► find card corners ──► homography + warpPerspective ──► ISP correction ──► (OCR)
          (rectifier/detect.py)     (rectifier/warp.py)          (rectifier/isp.py)  (rectifier/ocr.py)
```

1. **Corner detection** (`detect.py`). Candidate quads are generated four ways: auto-Canny
   edges, Otsu masks (card lighter or darker than the background), Canny on the saturation
   channel, and a GrabCut foreground mask. Each contour's convex hull is reduced to 4 points
   with `approxPolyDP`. A fifth source builds quads from **4 Hough lines** (two roughly
   parallel pairs). That one handles the hardest case in this scenario: a cast shadow that
   runs from the card onto the ground, where every region-based method merges card and shadow
   into one blob. Candidates are scored by `sqrt(area) × rectangularity × edge-support²`,
   where edge support is the fraction of the outline that lies on image edges. Corners are
   ordered TL, TR, BR, BL and refined to sub-pixel accuracy.
2. **Rectification** (`warp.py`). `getPerspectiveTransform` + `warpPerspective`. The output
   aspect ratio comes from the quad's edge lengths and snaps to the ISO/IEC 7810 ID-1 card
   ratio (85.60 × 53.98 mm) when it is within 8%.
3. **ISP-style correction** (`isp.py`), run on the rectified card only:
   - **Denoise** (bilateral). This comes first because the next step amplifies noise.
   - **White balance**: Shades-of-Gray (p = 6) by default. Gray-World and White-Patch are
     also available.
   - **Shading correction / flat-field**: a grey-scale morphological *closing* removes the
     dark text and leaves the illumination map, sharp shadow edge included. The L channel
     (Lab) is divided by that map, with the gain capped at 4×. A `per_channel` mode divides
     B, G and R separately, which also performs *local* white balance (sunlit areas are warm,
     shade is blue from skylight).
   - **CLAHE** on L (optional, see results). There is also an unsharp mask and an
     adaptive-threshold "scan" output.
4. **Stretch goal: OCR** (`ocr.py`). Tesseract via `pytesseract`, scored by character
   accuracy (1 − CER, Levenshtein) or, for specimen cards, by word recall. There is also an
   optional 0/90/180/270° auto-orientation based on OCR confidence.

## Results

Two benchmarks with ground truth are reported: fully synthetic scenes, and semi-real scenes
built from real ID-card specimen artwork.

**Synthetic** (40 images, `scripts/make_synthetic.py`, seed 0). These are rendered fake pilgrim
ID cards and luggage tags under random perspective, a warm sun gradient, a hard bluish cast
shadow, specular glare, noise and JPEG compression. Ground truth is the exact printed text.

**Semi-real** (40 images, `scripts/make_semireal.py --per-card 8`). Real ID-card *specimen*
artwork from Wikimedia Commons (Swiss, Dutch, Italian and two Slovak specimens with fictional
holders) is pasted into the same synthetic harsh-light scenes. The Croatian specimen is skipped
because it is a portrait-format card. The reference is the set of words Tesseract reads with
confidence ≥ 80 on the clean scan, and the score is word recall.

| Variant (applied after rectification unless noted) | Synthetic: char. accuracy | Semi-real: word recall |
|---|---|---|
| raw photo, no rectification | 33.2% | 7.3% |
| rectified only | 50.5% | 29.0% |
| + white balance | 50.6% | 29.3% |
| + CLAHE (clip 2), the brief's "WB + CLAHE" | 59.1% | 30.6% |
| + WB + shading correction | 83.7% | 58.4% |
| **default: denoise + WB + shading** | **85.2%** | **59.6%** |
| default + CLAHE clip 1.2 | 83.2% | 58.2% |
| default + CLAHE clip 2.0 | 81.5% | 40.6% |
| default, per-channel shading | 83.6% | 63.3% |
| default + adaptive-threshold binarisation | 79.8% | 52.3% |
| default with ground-truth corners (upper bound for detection) | 85.1% | 64.4% |

![Semi-real: Swiss specimen card in a synthetic harsh-sun scene, detected, rectified, white-balanced and shading-corrected](docs/semireal_swiss_specimen.jpg)

*Semi-real example. Card artwork: [NIDK-front.jpg](https://commons.wikimedia.org/wiki/File:NIDK-front.jpg) (Swiss identity card specimen, Wikimedia Commons, CC BY 3.0 CH; author on the file page). This figure is a derivative under the same licence.*

Corner detection found the card in 40/40 synthetic and 40/40 semi-real images. The median
corner error was 0.13% and 0.05% of the card diagonal. Corners were within 2% of the diagonal
in 38/40 and 33/40 images.

**Takeaways:**

- Rectification alone roughly quadruples OCR on the specimens (7 % → 29 % word recall).
- **Shading correction is the stage that matters for harsh sun and shadow.** It adds about
  30 points on both benchmarks, far more than white balance or CLAHE.
- CLAHE helps only when there is no shading correction. Applied after it, CLAHE re-amplifies
  noise in the formerly shadowed region and *lowers* accuracy, so the default leaves it off
  (turn it on with `--clahe`). This departs from the brief's suggested pipeline, and the
  ablation above is the evidence for that choice.
- Per-channel shading helps on the colourful specimen cards but not on the plain synthetic
  ones.

### Real luggage-tag photos (qualitative)

Two openly licensed photos of real bag tags (US Airways and China Eastern, both public domain)
were run through the default pipeline. They are flat, evenly lit scans, so they test detection on
real tag layouts rather than harsh light, and there is no text ground truth.

![Real US Airways bag tag: the detector picks the inner label, not the whole tag](docs/real_tag_us_airways.jpg)

- **US Airways:** the detector picks the white barcode label printed *inside* the tag instead of
  the whole tag. That label is a clean rectangle, so its rectification is correct and Tesseract
  reads the tag number `0037028136` and "US AIRWAYS". Shading correction blotches the large black
  "RUSH" panel, the known weakness with big dark areas (see Limitations).
- **China Eastern:** the tag is folded around the handle, so no single quadrilateral exists. The
  detector fits a quad across the yellow fold and the result is unreadable.

Both failures come from the same assumption: the target is one flat rectangle with a clear outer
border. Real bag tags are long, folded and made of several printed panels.

To regenerate: `python scripts/make_synthetic.py --n 40 && python scripts/evaluate.py data/synthetic`
(about 2.5 min with Tesseract), and likewise for `data/semireal`.

## How to run

```bash
pip install -r requirements.txt
# Tesseract binary for the OCR stretch goal:
#   Ubuntu: sudo apt install tesseract-ocr   macOS: brew install tesseract
#   Windows: https://github.com/UB-Mannheim/tesseract/wiki
# (add tesseract-ocr-ara / the 'ara' traineddata to try Arabic text)

python scripts/run.py photo.jpg --debug --ocr          # outputs/photo_enhanced.png + stage sheet + text
python scripts/run.py data/captured/ --binary          # whole folder
python scripts/run.py photo.jpg --corners 120,80 900,95 910,600 110,580   # manual corners
python scripts/run.py photo.jpg --clahe --flatten per_channel --wb gray_world  # try other stages

python scripts/make_synthetic.py --n 50                # synthetic benchmark
python scripts/download_samples.py                     # real samples from Wikimedia Commons
python scripts/make_semireal.py                        # specimen cards in harsh-light scenes
python scripts/evaluate.py data/synthetic              # -> outputs/eval/{results.csv,summary.md}

python -m pytest tests                                 # 14 tests, about 6 s
```

From Python:

```python
import cv2
from rectifier import process, ISPConfig
res = process(cv2.imread("photo.jpg"), isp=ISPConfig(clahe=False))
cv2.imwrite("card.png", res.enhanced)
```

## Data and licences

Nothing under `data/` or `outputs/` is committed (see the root `.gitignore`).

| Set | How to get it | Ground truth |
|---|---|---|
| `data/synthetic/` | `python scripts/make_synthetic.py --n 50` | exact text + corners (`.json`) |
| `data/real/` | `python scripts/download_samples.py` (Wikimedia Commons, list in `samples/commons_manifest.json`) | none; writes `data/real/ATTRIBUTION.md` |
| `data/semireal/` | `python scripts/make_semireal.py` (after downloading) | corners + reference words |
| `data/captured/` | any further photos | `<name>.json` with `{"text": ...}` (and optional `"corners"`) per image |

`samples/commons_manifest.json` lists openly licensed files picked for this project:

- **`id_specimen`** (6 files, public domain / CC0 / CC BY): official specimen cards
  (Swiss, Dutch, Slovak ×2, Italian, Croatian). They show fictional holders, so there is no
  real personal data.
- **`tag_photo`** (5 files, CC BY-SA 4.0 / CC BY 2.0 / public domain): real photos of luggage
  and bag tags.

The licence and author of every file are read live from the Commons API and written to
`data/real/ATTRIBUTION.md`. CC BY / BY-SA files require that attribution wherever they are shown.

8 of the 11 files were used for this report: the 6 specimens and 2 of the 5 tag photos. Wikimedia
rate-limited the other 3 tag photos. `docs/real_tag_us_airways.jpg` is made from the public-domain
US Airways tag photo.

## Limitations and next steps

- **Assumes the card does not touch the image border** (GrabCut is initialised with a
  border-is-background rectangle, and quads that touch every border are rejected).
- **No real photos of cards or tags under harsh outdoor light were evaluated.** The real
  part of the benchmark is real card artwork in synthetic lighting (semi-real), plus two real,
  evenly lit bag-tag scans. No openly licensed set of harsh-light photos with text ground
  truth was available.
- **Scoring weights were tuned on synthetic data** (`AREA_EXP`, `SUPPORT_EXP` in
  `detect.py`). On a held-out synthetic seed, 90% of cards came within 10 px. Real photos
  may need different weights. The usual failure is choosing the boundary between a coloured
  header band and the white body instead of the true card edge.
- **Shading correction assumes a mostly light card background with dark print.** It washes
  out large dark areas such as coloured header bands and the photo, as in the example image
  above. That is fine for OCR but not for a pretty "scan". For dark cards, invert first or
  use `--flatten none --clahe`.
- **The synthetic shadow is a hard polygon.** Real shadows are softer and have penumbrae,
  which makes shading correction easier but corner detection a little harder.
- **The semi-real reference is Tesseract's own reading of the clean scan.** Words it misreads
  even on the clean scan are simply not counted, so the score measures recovery relative to a
  perfect scan, not absolute OCR quality.
- The aspect ratio from edge lengths is approximate under strong perspective. A proper
  estimate needs camera intrinsics (Zhang 2006, "whiteboard scanning"), which is a good
  extension.
- Tesseract is English-only here. Pilgrim documents often mix Arabic and Latin text, so
  `lang="ara+eng"` is the obvious next step.

## Project layout

```
pilgrim-id-tag-rectifier/
├── rectifier/        detect.py, warp.py, isp.py, ocr.py, pipeline.py, synth.py
├── scripts/          run.py, evaluate.py, make_synthetic.py, download_samples.py, make_semireal.py
├── samples/          commons_manifest.json (which Commons files, and why)
├── tests/            pytest suite
└── docs/             README figures (synthetic tag, semi-real specimen, real tag)
```
