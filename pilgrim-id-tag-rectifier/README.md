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

Two benchmarks can be run here. Real bag-tag photos are listed in the manifest but could
not be downloaded yet (see *Data*).

**Synthetic** (40 images, `scripts/make_synthetic.py`, seed 0). These are rendered fake pilgrim
ID cards and luggage tags under random perspective, a warm sun gradient, a hard bluish cast
shadow, specular glare, noise and JPEG compression. Ground truth is the exact printed text.

**Semi-real** (24 images, `scripts/make_semireal.py`). Real ID-card *specimen* artwork from
Wikimedia Commons (Swiss, Slovak and Italian specimens with fictional holders) is pasted into
the same synthetic harsh-light scenes. The reference is the set of words Tesseract reads with
confidence ≥ 80 on the clean scan, and the score is word recall.

| Variant (applied after rectification unless noted) | Synthetic: char. accuracy | Semi-real: word recall |
|---|---|---|
| raw photo, no rectification | 33.2% | 9.6% |
| rectified only | 50.5% | 32.8% |
| + white balance | 50.6% | 33.6% |
| + CLAHE (clip 2), the brief's "WB + CLAHE" | 59.1% | 33.9% |
| + WB + shading correction | 83.7% | 64.5% |
| **default: denoise + WB + shading** | **85.2%** | **66.9%** |
| default + CLAHE clip 1.2 | 83.2% | 62.7% |
| default + CLAHE clip 2.0 | 81.5% | 37.8% |
| default, per-channel shading | 83.6% | 69.1% |
| default + adaptive-threshold binarisation | 79.8% | 52.7% |
| default with ground-truth corners (upper bound for detection) | 85.1% | 72.6% |

Corner detection found the card in 40/40 synthetic and 24/24 semi-real images. The median
corner error was 0.13% and 0.05% of the card diagonal. Corners were within 2% of the diagonal
in 38/40 and 21/24 images.

**Takeaways:**

- Rectification alone more than triples OCR on the specimens.
- **Shading correction is the stage that matters for harsh sun and shadow.** It adds about
  30 points, far more than white balance or CLAHE.
- CLAHE helps only when there is no shading correction. Applied after it, CLAHE re-amplifies
  noise in the formerly shadowed region and *lowers* accuracy, so the default leaves it off
  (turn it on with `--clahe`). This departs from the brief's suggested pipeline, and the
  ablation above is the evidence for that choice.
- Per-channel shading helps on the colourful specimen cards but not on the plain synthetic
  ones.

To regenerate: `python scripts/make_synthetic.py --n 40 && python scripts/evaluate.py data/synthetic`
(about 2.5 min with Tesseract), and likewise for `data/semireal`.

## Data

Nothing under `data/` or `outputs/` is committed (see the root `.gitignore`).

| Set | How to get it | Ground truth |
|---|---|---|
| `data/synthetic/` | `python scripts/make_synthetic.py --n 50` | exact text + corners (`.json`) |
| `data/real/` | `python scripts/download_samples.py` (Wikimedia Commons, list in `samples/commons_manifest.json`) | none; writes `data/real/ATTRIBUTION.md` |
| `data/semireal/` | `python scripts/make_semireal.py` (after downloading) | corners + reference words |
| `data/captured/` | your own photos (below) | type the text into a `.json` per image |

`samples/commons_manifest.json` lists openly licensed files picked for this project:

- **`id_specimen`** (6 files, public domain / CC0 / CC BY): official specimen cards
  (Swiss, Dutch, Slovak ×2, Italian, Croatian). They show fictional holders, so there is no
  real personal data.
- **`tag_photo`** (5 files, CC BY-SA 4.0 / CC BY 2.0 / public domain): real photos of luggage
  and bag tags.

The licence and author of every file are read live from the Commons API and written to
`data/real/ATTRIBUTION.md`. CC BY / BY-SA files require that attribution if you show them in
a report.

> **Status:** Wikimedia rate-limited this cloud sandbox (HTTP 429), so only 3 specimens
> (Swiss NIDK, Slovak biometric, Italian CIE) were downloaded and none of the real bag-tag
> photos were. From a normal connection, `download_samples.py` (which waits between files and
> honours `Retry-After`) should fetch all of them. I also have not checked by eye that each
> `tag_photo` suits rectification. Some may show the tag hanging off a bag at a steep angle.

### Photos to capture yourself (what the brief asks for)

The brief wants self-captured photos under *deliberately harsh, mixed outdoor lighting*. Aim
for 30–50 images. Do **not** use a real person's ID. Use your university card with the photo
and number covered, a printed mock-up (render one with `rectifier.synth.make_card`), or a
luggage tag you fill in with made-up details.

1. **Midday sun, hard shadow across the card**: a pen, a hand or a lanyard throws a shadow
   over half the text. 8–10 shots.
2. **Sun + shade split**: the card half in direct sun, half in building shade. 5 shots.
3. **Glare**: a laminated card tilted until a specular highlight sits on the text. 5 shots.
4. **Strong colour cast**: late-afternoon orange sun, and blue open shade. 5 shots.
5. **Steep perspective**: 30–60° off-axis, in landscape and portrait, card rotated in the frame.
   8–10 shots.
6. **Busy / low-contrast backgrounds**: white card on white marble, card on a patterned
   prayer rug, a tag hanging on a dark suitcase. 5–8 shots.
7. **Controls**: the same cards flat, in even indoor light. Their OCR is your upper bound.

For each photo, save `<name>.json` with `{"text": "<every line printed on the card>"}`. Add
`"corners": [[x,y],…]` (TL, TR, BR, BL) if you want corner error too, which you can click in
any image viewer. `scripts/evaluate.py data/captured` then gives the same tables as above.

## Usage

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

## Assumptions, guesses and limitations

- **Assumes the card does not touch the image border** (GrabCut is initialised with a
  border-is-background rectangle, and quads that touch every border are rejected).
- **Scoring weights were tuned on synthetic data** (`AREA_EXP`, `SUPPORT_EXP` in
  `detect.py`). On a held-out synthetic seed, 90% of cards came within 10 px. Re-tune them
  once you have real photos. The usual failure is choosing the boundary between a coloured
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

## Layout

```
pilgrim-id-tag-rectifier/
├── rectifier/        detect.py, warp.py, isp.py, ocr.py, pipeline.py, synth.py
├── scripts/          run.py, evaluate.py, make_synthetic.py, download_samples.py, make_semireal.py
├── samples/          commons_manifest.json (which Commons files, and why)
├── tests/            pytest suite
└── docs/             README figure (synthetic data only)
```
