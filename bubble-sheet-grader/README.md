# Automated Bubble-Sheet Exam Grader

Grade multiple-choice bubble sheets from a **phone photo**, not a scanner. The grader finds the sheet,
straightens it, reads the student ID and every answer, scores it against an answer key and produces an
item analysis for the whole class. Sheets with double or unclear marks go to a **manual review queue**
instead of being silently mis-graded.

CSE381 Computer Vision, capstone catalog Project 5 (Tier 1).

| Phone photo (synthetic) | Graded output |
|---|---|
| ![photo](docs/sample_photo.jpg) | ![graded](docs/sample_graded.jpg) |

In the graded image, green means correct, red is a wrong mark, blue is the right answer the student
missed, `!!` means more than one bubble was filled and `?` means a faint or unclear mark.

## Pipeline

```
photo ─► grayscale ─► adaptive threshold ─► contours ─► 4 solid square corner markers
      ─► homography (cv2.getPerspectiveTransform) ─► canonical 1260×1782 sheet (6 px/mm)
      ─► orientation check (small square next to the top-left marker; handles 90/180° turns)
      ─► adaptive threshold ─► contour detection of bubbles ─► snap the template grid to detected bubbles
      ─► fill score per bubble ─► decision per question (answer / blank / multiple / ambiguous)
      ─► compare with answer key ─► per-student score + item analysis + review queue
```

| Step | File | Notes |
|---|---|---|
| Template geometry | `bubble_grader/layout.py` | Everything in mm on A4. The same object prints the sheet and reads it. |
| Printable sheet | `bubble_grader/template.py` | 60 questions × A–E, 7-digit student ID, 4 corner markers + orientation mark. |
| Rectification | `bubble_grader/rectify.py` | Marker candidates = solid, square, 4-vertex contours. Picks the 4 similar-size ones enclosing the largest quad, then tries the 4 corner orders and keeps the one where the orientation mark is dark. |
| Bubble reading | `bubble_grader/reader.py` | Adaptive threshold + circular contours refine bubble positions. The **fill score** is the mean darkness inside 70 % of the bubble radius (so the printed ring is ignored), normalised by the local paper colour (grey closing) and by the darkness of the printed markers. 0 means clean paper and 1 means as dark as printed black. |
| Scoring + analysis | `bubble_grader/grading.py` | Scores, facility index, discrimination index, option counts, review queue. |
| Synthetic data | `bubble_grader/synth.py` | Fills the template with simulated pen marks, then fakes a phone photo of it. |
| Template-free check | `bubble_grader/inspect_sheet.py` | Runs bubble detection and fill scoring on *any* sheet; used on real internet images (see below). |

### Stretch goal: flag instead of mis-grade

Each bubble's fill score is compared with two thresholds that adapt to the sheet. The grader estimates
the student's *typical* mark darkness (the median of the clearly-marked bubbles), so a soft-pencil sheet
is judged against its own marks rather than against a black-pen sheet.

* `score ≥ 0.72 × typical` means **filled**, and `score < 0.30 × typical` means **empty**.
* Two or more filled bubbles in a question gives `MULTI`, scored 0 and flagged `multiple`.
* Anything in between (a faint mark, a tick instead of a fill, a badly erased answer) is flagged
  `ambiguous`. The darkest bubble is kept as a provisional answer.
* Student-ID digits that are blank, double or faint are flagged as well.
* A sheet whose markers cannot be found is marked `failed`. If under 60 % of the bubbles line up with
  the template, the sheet is flagged for review.

Any sheet with a flag gets `status=review` in `scores.csv` and a row in `review_queue.csv` that lists
the questions to check by hand.

## Results

These numbers come from simulated sheets, not real ones. Every photo has a random perspective tilt,
±5–12° rotation, uneven lighting, sometimes a soft shadow, blur, noise and JPEG compression. One in
seven is upside down.

* 38 development photos (seeds 1 and 7): 0 misread answers, 0 misread IDs, and every injected double
  mark and faint mark was flagged.
* 100 photos, all in "hard" mode (seed 11): 98 read with **0 misread answers or IDs** and every
  injected double or faint mark flagged. The other 2 had a corner square hidden by the tilt and were
  reported as `failed` instead of being guessed.

Fill-score separation on synthetic data: clean pen fills score about 0.64–0.96, faint pencil about
0.42–0.54, cleanly erased marks about 0.11–0.25 and empty bubbles under 0.06.

## How to run

```bash
cd bubble-sheet-grader
pip install -r requirements.txt

# 1. Print the template (also writes a PNG preview and the layout JSON)
python -m bubble_grader template --out templates/answer_sheet.pdf

# 2. No real sheets yet? Make 20 synthetic phone photos with ground truth
python -m bubble_grader synth --out data/synthetic --n 20 --questions 40

# 3. Grade a folder of photos
python -m bubble_grader grade data/synthetic/images --key data/synthetic/answer_key.csv --out outputs/

pytest            # end-to-end tests on freshly generated synthetic sheets (~10 s)
```

`outputs/` then holds:

| File | Content |
|---|---|
| `scores.csv` | One row per sheet: student ID, score, %, status, flags, every answer read |
| `item_analysis.csv` | Per question: key, **facility** p (share correct), **discrimination** D (top 27 % minus bottom 27 %), counts per option, blanks, multiples, notes such as `hard`, `easy`, `poor discrimination`, and `distractor X beats key: check key` |
| `review_queue.csv` | Sheets that need a human look, with reasons |
| `annotated/*.jpg` | The rectified sheet with marks coloured as above |

**Answer key format** (`examples/answer_key_40q.csv`): CSV with `question,answer`. `BD` accepts either
B or D, and `*` gives everyone the mark (useful for a cancelled question). The key may be shorter than
the 60-question sheet; only the first *N* questions are graded.

**Custom sheet:** edit a copy of `templates/answer_sheet.layout.json` (number of questions/choices, ID
digits, pitches) and pass `--layout my_layout.json` to *every* command, both `template` and `grade`.

## Data and licences

Real bubble-sheet photos online use **other layouts** (their own markers and grids), so the full grader
cannot read them; it needs this project's printed template. They are still useful for testing the
template-independent half of the pipeline on real paper, ink, scanners and phone cameras. That half
covers bubble contour detection, the illumination-normalised fill score and the adaptive
filled/empty/ambiguous decision. `bubble_grader/inspect_sheet.py` runs just that half on any image:

```bash
python scripts/fetch_real_samples.py     # 15 images -> data/real_samples/ (git-ignored, ~7 MB)
python scripts/eval_real_samples.py      # table + annotated images in outputs/real_samples/
python -m bubble_grader inspect some_photo.jpg   # any single image
```

**Source and license:** all images come from [OMRChecker](https://github.com/Udayraj123/OMRChecker) at
commit `cb8e168` (MIT license), listed in `scripts/real_samples.json`. They were contributed to that
repository by its community. The two "Adrian" sheets originally come from the PyImageSearch OMR
tutorial. Nothing is committed here; the script downloads them. A watermarked stock photo in that
repository was deliberately left out.

Template-free mode differs from the main grader in one way: many real sheets print the letter *inside*
each bubble, so an unmarked bubble is not blank paper. Here the thresholds are placed between two
clusters of fill scores (Otsu), instead of assuming that empty bubbles score about 0.

Results (filled counts checked by eye on the 4 sheets that have an `expected_filled` value):

| Image | Type | Bubbles found | Filled | Expected | Verdict |
|---|---|---|---|---|---|
| adrian_omr | phone photo, letters in bubbles | 25/25 | 5 | 5 | correct; 2 heavy letters ("B", "D") flagged ambiguous |
| adrian_omr_2 | phone photo, letters in bubbles | 25/25 | 5 | 5 | correct; 1 flagged ambiguous |
| RTLSampleBubbleSheet | scan | 34/34 | 7 | 7 | correct |
| Shamanth omr_sheet_01 | scan, elliptical bubbles | 31/32 | 7 | 8 | one wide elliptical mark missed (the detector looks for circles) |
| sample4 (3 photos) | phone photos, sheet small in frame | 62–80 | 14–16 | not labelled | looks right on visual check |
| UmarFarootAPS scan-type-2 | 200-question scan, blue ink | 845 | 108 | not labelled | **many dark-blue fills missed**: a known weakness |
| sample1, sample5 | square boxes, not circles | — | — | — | out of scope: only round bubbles are detected |

Takeaways for the main grader: the fill score and decision rule hold up on real ink and real cameras.
The weak spots are non-circular marks and heavy ink that spills over the printed ring. Our own template
avoids both, because it uses round bubbles with no letters inside and reads them at known positions
instead of relying on contour detection alone. **Real sheets filled on this template are still
needed**, as described in the next section.

## What to capture yourself

The brief asks for 10–20 real sheets filled by volunteers. To collect them:

1. Print `templates/answer_sheet.pdf` **at 100 % / "actual size"** on A4 (no "fit to page"). Print about
   20 copies.
2. Write a 30–40 question answer key as a CSV like `examples/answer_key_40q.csv`.
3. Have 10–20 volunteers fill them. Ask for a mix:
   * Most should fill normally, half with a pen and half with an HB pencil.
   * 2–3 sheets should include a deliberate double mark, a tick or cross instead of a fill, a lightly
     erased and changed answer, and a blank question.
   * Each sheet needs a 7-digit ID filled in the ID grid.
4. Photograph every sheet with a phone and vary the conditions: flat on a desk, slightly tilted, under
   room light, near a window, with a hand shadow, and one or two upside down. Keep all 4 corner squares
   in frame.
5. Save the photos to `data/real/images/` (git-ignored). For evaluation, write down what each volunteer
   *meant* to answer in `data/real/truth/<photo-name>.json` using the same format as the synthetic
   truth files (`student_id`, `answers`, `expect_flag`).
6. Run `python -m bubble_grader grade data/real/images --key data/real/answer_key.csv --out outputs/real`
   and check `review_queue.csv` and the annotated images.

If real pencil marks are flagged too often, lower `--filled-rel` (for example to 0.65). If stray marks
are read as answers, raise it. Datasets and outputs stay out of git (see the root `.gitignore`).

## Limitations and next steps

### Assumptions to check

* **A4 paper.** On US Letter the layout must be adjusted, because the markers sit 15 mm from the edges.
* **60 questions × 5 choices and a 7-digit ID** are guesses at a typical CSE quiz. Change them through
  the layout JSON.
* The thresholds (0.72 / 0.30 of the typical mark) were tuned on synthetic data and must be
  re-checked on the real sheets.
* The **typical mark** estimate needs at least 3 clearly filled bubbles on a sheet. If there are fewer,
  it falls back to 0.85.
* There is no handwriting OCR. The name and the handwritten ID boxes are not read, only the bubbled ID.

### Possible extensions

* Live webcam mode: run `rectify` on every frame and grade once the markers stay stable.
* Several exam versions using a bubbled "form A/B/C" field and one key per form.
* A small web UI for the review queue (click a flagged question to see the crop and override it).

## Project layout

```
bubble-sheet-grader/
├── bubble_grader/
│   ├── template.py / layout.py   # printable sheet and its bubble layout
│   ├── rectify.py                # find the sheet and warp it flat
│   ├── reader.py                 # bubble fill measurement
│   ├── grading.py                # scoring against the answer key, flags
│   ├── pipeline.py / cli.py      # end-to-end grading (`python -m bubble_grader`)
│   ├── synth.py                  # synthetic phone photos with ground truth
│   └── inspect_sheet.py          # debug views
├── templates/                    # answer_sheet.pdf + layout JSON
├── examples/answer_key_40q.csv
├── scripts/                      # fetch and evaluate the real sample sheets
├── tests/
└── docs/                         # figures
```
