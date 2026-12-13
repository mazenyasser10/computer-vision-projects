# Sports Court Line Detector & Top-Down Tactical View

CSE381 capstone catalog, **Project 6** (Tier 1, solo-friendly).

Take one broadcast-style photo of a basketball or futsal court, find the court
line markings, fit them to a metric court template, and warp the view into a
top-down "tactical board". Stretch goal: click players or the ball and see
them projected onto the board in metres.

![pipeline on a synthetic scene](docs/pipeline_synthetic.jpg)

## Pipeline

| Brief step | Where | What it does |
|---|---|---|
| Colour/edge line segmentation | `courtview/lines.py` | seeded (deterministic) k-means (Lab) **floor mask**; **line mask** = white top-hat on lightness OR black-hat on saturation (white paint is less saturated than wood, which keeps faint lines on light maple); a second *dark* polarity (black-hat on lightness) handles dark lines on light wood |
| Hough line detection | `courtview/lines.py` | **LSD** segments kept only where they run along paint, plus probabilistic Hough on the mask; collinear segments merged and refitted with `cv2.fitLine`, ranked by pixel support |
| Match lines to the court template | `courtview/calibrate.py` | hypothesise-and-verify: every pair of image lines that could be parallel on the floor (their vanishing point is not on the floor) x every pair of template lines, both axes, both orders |
| Homography | `courtview/calibrate.py` | 4 line intersections give H for each hypothesis (batched 8x8 solves). A fast score (samples of **all** markings on a distance transform of the line mask, times the share of the court that lands on the floor) keeps the top 2500; those are re-ranked by an F1 of *recall* (template on paint) and *precision* (floor paint explained by the template), which stops squashed fits from winning; the best 15 are refined ICP-style and a refinement is kept only if it raises F1. `pipeline.calibrate` runs bright/dark polarity x the top floor clusters and keeps the best |
| Warp to top-down view | `courtview/render.py` | `warpPerspective` of the photo into the court frame + a clean tactical diagram |
| Stretch: project clicked positions | `court_view.py --click/--points` | image pixel -> H^-1 -> metres on the board |

Court templates (`courtview/templates.py`): FIBA basketball (28 x 15 m),
NBA (28.65 x 15.24 m) and futsal (40 x 20 m), all in metres.

Because courts are mirror-symmetric, a photo alone cannot tell which half or
side is which; the tactical view may come out mirrored. That is inherent, not
a bug (the evaluation scores up to that symmetry).

## Results

### Synthetic scenes (`python evaluate.py --n 10`)

`courtview/synth.py` renders a court through a pinhole camera placed in the
stands (random height, distance, focal length, aim), on a wood/plastic floor
with plank texture, a speckled "crowd" background, coloured player ellipses,
a ball, a lighting gradient, noise and blur. Every image has its exact
homography, so the error is measured in metres on the court plane (mean over
a 1 m grid of visible court points, up to the court's mirror symmetry).
Success = error < 0.5 m. "Player err" is the stretch goal: true foot pixels
projected back with the estimated H.

| Court | View | Scenes | Success (< 0.5 m) | Median error (successes) | Player error |
|---|---|---|---|---|---|
| basketball | full | 10 | 80% | 0.02 m | 0.02 m |
| basketball | partial | 10 | 50% | 0.04 m | 0.04 m |
| futsal | full | 10 | 70% | 0.02 m | 0.04 m |
| futsal | partial | 10 | 30% | 0.09 m | 0.08 m |

*full* = whole court visible, *partial* = zoomed view with 1-3 corners visible.
About 3.5-8 s per 1280x720 image on a CPU (it now tries several mask variants
and checks 2500 hypotheses in full). n = 10 per row, so each percentage is
+/- about 15 points; the earlier n = 20 run of the previous version gave 65/45/65/45%.

### Real photos (Wikimedia Commons)

Ten openly licensed photos (arenas from the stands, a drone shot of outdoor
courts, an outdoor futsal pitch) are listed in `samples/real_images.json`
with a floor hint for each; `download_samples.py` fetches them.

![real photo, manual calibration](docs/real_capital_one_manual.jpg)

* **Manual mode + stretch goal works on real photos.** Above: the CC0 Capital
  One Arena photo, six hand-clicked keypoints (four corners and both ends of
  the centre line), NBA template, and four players + two referees projected
  onto the board.
* **Automatic mode is still much weaker on real photos than on synthetic
  ones: 2 of 10 correct with the floor hint, 1 of 10 without it.**
  `python evaluate_real.py` (add `--no-hints` for fully automatic) prints a
  fit score per photo and, where hand keypoints exist, the error against them:

  | Photo | With floor hint | Without hint |
  |---|---|---|
  | Capital One Arena (NBA) | correct, 0.16 m from hand keypoints | wrong |
  | Mall of Asia Arena (FIBA) | correct, 0.40 m from hand keypoints | correct |
  | the other 8 | wrong | wrong |

  "Correct" was judged by eye on the overlays and, for these two photos,
  against hand-clicked keypoints in `samples/real_images.json`. The previous
  version got 1/10 (Mall of Asia) and was ~18 m off on Capital One. The drone
  shot of outdoor courts (Espace) fits a plausible-looking court onto the
  inner lines of the wrong court, so a high fit score is not proof of a
  correct fit. The main failure causes seen:
  1. the floor mask picks the crowd or the run-off area (hence `--floor-point`);
  2. sponsor logos, painted keys and wood grain create many strong "lines";
  3. low-contrast white lines on light maple (AIS Arena photos);
  4. end-on or low views where too few lines of one direction are visible
     (Williams, Moby, LionTree, the futsal pitch).

So treat the real-photo auto mode as a first version: the scoring and
geometry are solid (synthetic results), the weak part is the line/floor
segmentation on cluttered real courts. Ideas for next steps are below.

## How to run

```bash
pip install -r requirements.txt

# 1) synthetic data with exact ground truth
python make_synthetic.py --court basketball --n 5 --out data/synthetic
python court_view.py data/synthetic/basketball_full_0000.jpg --court basketball

# 2) real photos (openly licensed, see below)
python download_samples.py
python evaluate_real.py                  # overlays + tactical views in outputs/real/

# 3) your own photo
python court_view.py my_court.jpg --court futsal --floor-point 640,600 --click
python court_view.py my_court.jpg --court basketball \
    --corners "40,610;1240,600;905,300;300,305" --points "512,440;730,388" --labels "A,B"
```

Outputs (in `outputs/`): `<name>_overlay.jpg` (template drawn on the photo),
`<name>_warp.jpg` (photo warped top-down), `<name>_tactical.jpg` (clean board
with projected positions) and `<name>_result.json` (H and positions in metres).

Options:
* `--floor-point x,y`: one pixel on the playing surface. On real photos the
  automatic floor detection often picks the wrong surface (crowd, run-off,
  stage), and this single hint fixes the floor mask.
* `--manual` / `--corners`: manual calibration from the four court corners
  (near-left, near-right, far-right, far-left). Always works when the corners
  are visible, and is how the real-photo figure below was made.
* `--click` (needs desktop OpenCV) or `--points`: positions to project.
* `--debug`: also save the line and floor masks.

## Data and licences

Downloaded on demand by `download_samples.py` (not committed). Only the CC0
Capital One photo is used in a committed figure.

| Photo | Author | Licence | Template |
|---|---|---|---|
| [Capital One Arena interior 2017-04-19.jpg](https://commons.wikimedia.org/wiki/File:Capital_One_Arena_interior_2017-04-19.jpg) | Daniel Lobo | CC0 | `nba` |
| [Mall of Asia Arena Basketball FIBA Asia 2013.jpg](https://commons.wikimedia.org/wiki/File:Mall_of_Asia_Arena_Basketball_FIBA_Asia_2013.jpg) | WayKurat | CC BY-SA 3.0 | `basketball` |
| [LionTree Arena interior, RIMAC Sports Complex, UC San Diego.jpg](https://commons.wikimedia.org/wiki/File:LionTree_Arena_interior,_RIMAC_Sports_Complex,_UC_San_Diego.jpg) | Greenstrat | Public domain | `basketball` |
| [Williams arena ct.JPG](https://commons.wikimedia.org/wiki/File:Williams_arena_ct.JPG) | Dlz28 at English Wikipedia | Public domain | `basketball` |
| [Moby Arena Interior.jpg](https://commons.wikimedia.org/wiki/File:Moby_Arena_Interior.jpg) | Porterland | CC BY-SA 4.0 | `basketball` |
| [AIS Arena interior, January 2026 01.jpg](https://commons.wikimedia.org/wiki/File:AIS_Arena_interior,_January_2026_01.jpg) | DaHuzyBru | CC BY-SA 4.0 | `basketball` |
| [AIS Arena interior, January 2026 02.jpg](https://commons.wikimedia.org/wiki/File:AIS_Arena_interior,_January_2026_02.jpg) | DaHuzyBru | CC BY-SA 4.0 | `basketball` |
| [AIS Arena interior, January 2026 05.jpg](https://commons.wikimedia.org/wiki/File:AIS_Arena_interior,_January_2026_05.jpg) | DaHuzyBru | CC BY-SA 4.0 | `basketball` |
| [Pistas de futsal del Complejo Deportivo Sur.jpg](https://commons.wikimedia.org/wiki/File:Pistas_de_futsal_del_Complejo_Deportivo_Sur.jpg) | Laborinquen | CC0 | `futsal` |
| [Espace de basket 2.jpg](https://commons.wikimedia.org/wiki/File:Espace_de_basket_2.jpg) | Abdoulayelelewal237 | CC0 | `basketball` |

CC BY-SA images: you may reuse them with attribution under the same licence;
see each file page for the full terms.

## What to capture yourself

The brief prefers a campus court. To make the evaluation real, please take:

1. **10-20 photos of one campus court from the stands / a raised spot**, phone
   held landscape, whole court in frame, from 3-4 positions along the
   sideline and one from behind a baseline. Mid-day indoor lighting is fine.
2. **5 photos zoomed to half a court** (only one basket visible).
3. **A 30-60 s video from a fixed spot** while people play (we can run the
   pipeline per frame and use the projected positions for a heat map).
4. For each position, write down **which court** it is (FIBA basketball,
   NBA-style lines, or futsal) and, if you can, measure the court length and
   width with a tape or app so the template can be adjusted.
5. Optional ground truth: in each photo, note the pixel positions of the four
   corners (or run `court_view.py --manual` and save the JSON) so
   `evaluate_real.py` can score the automatic mode.

Put them in `data/real/` (not committed) and add entries to
`samples/real_images.json` with `"court"` and a `"floor_point"`.

## Limitations and next steps

### Next steps

* Learn the line mask instead of hand-tuning it (a small U-Net trained on the
  synthetic renderer, which already produces perfect masks), the usual fix
  for logos and wood grain.
* Use the centre circle / free-throw circles (ellipse fits) so half-court
  views with only one transverse line can be solved.
* Track H over video frames instead of solving each frame from scratch.
* Detect players automatically (a person detector's bottom-centre point)
  instead of clicking.

### Assumptions

* Court dimensions are the standard FIBA/NBA/FIFA-futsal ones, simplified
  (no restricted-area arcs, no futsal substitution zones). A campus court
  may differ; measure it if you can.
* Auto-mode thresholds were tuned on the synthetic renderer and the
  photos above, not on your own court yet.

## Project layout

```
court-tactical-view/
├── court_view.py          # CLI: photo -> overlay, top-down warp, tactical board (+ positions)
├── make_synthetic.py      # synthetic images + ground-truth JSON
├── evaluate.py            # accuracy on synthetic scenes
├── download_samples.py    # fetch the Wikimedia Commons photos
├── evaluate_real.py       # run on the real photos, compare with hand annotation
├── make_figures.py        # regenerate docs/ figures
├── courtview/
│   ├── templates.py       # FIBA / NBA / futsal court models in metres
│   ├── lines.py           # floor mask, line mask, LSD/Hough, merging
│   ├── calibrate.py       # hypotheses, scoring, ICP refinement, error metric
│   ├── synth.py           # camera model + synthetic scene renderer
│   ├── render.py          # overlays, warps, tactical board
│   └── pipeline.py        # glue used by the CLIs
├── samples/real_images.json
├── docs/                  # README figures (synthetic + CC0 photo only)
└── tests/test_pipeline.py # pytest -q tests
```
