# Sports Court Line Detector & Top-Down Tactical View

CSE381 capstone catalog, **Project 6** (Tier 1, solo-friendly).

Take one broadcast-style photo of a basketball or futsal court, find the court
line markings, fit them to a metric court template, and warp the view into a
top-down "tactical board". Stretch goal: click players or the ball and see
them projected onto the board in metres.

Extension: from a short clip filmed by a fixed camera, track all ten players
and the ball and draw TV-style analysis graphics on the tactical board: team
heatmaps, movement trails, a numbered pass map, distance and speed per player,
and a heatmap painted onto the floor of the camera view under the players.

![tracked possession: camera view with floor trails, live board with heatmap](docs/play.gif)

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

In short, the geometry and hypothesis scoring are reliable (synthetic
results), and the weak part of the automatic mode is line and floor
segmentation on cluttered real courts. Manual calibration from four
clicked points works on every real photo where the corners are visible.
Improvements are listed under Limitations and next steps.

## Player heatmaps, movement trails and pass map

`track_play.py` turns a clip from a fixed camera into analysis graphics on
the court diagram.

| Step | Where | What it does |
|---|---|---|
| Clean plate | `courtview/tracking.py` | per-pixel median of 25 frames spread over the clip: the players move, the court does not, so the median is an empty court |
| Court calibration | `courtview/pipeline.py` | the automatic line fit above runs on the clean plate, where no players hide the lines (or `--corners` for manual) |
| Team colours | `courtview/tracking.py` | k-means (k = 3) on foreground pixels in Lab; the two largest clusters are the kits. Pixels are labelled by chroma (a\*, b\*) only, since lightness changes across the arena. Labelling pixels rather than blobs splits a defender standing in front of an attacker into two detections |
| Detection | `courtview/tracking.py` | foreground (colour difference to the plate) per team, connected components, foot point = bottom centre of each blob, mapped to metres with H<sup>-1</sup> |
| Tracking | `courtview/tracking.py` | one constant-velocity track per player, greedy nearest-neighbour matching in metres with a 1.2 m gate; tracks coast through occlusions, and when two team mates merge into one blob the unmatched track shares that detection |
| Ball, holder, passes | `courtview/tracking.py` | ball = largest orange foreground blob; holder = the attacker whose silhouette contains it for at least 3 frames; a pass = holder changes after the ball was free for at least 2 frames and travelled at least 2.5 m |
| Graphics | `courtview/analytics.py` | Gaussian-smoothed occupancy (1.1 m) on the board with the inferno colour map; trails that fade from old to recent; dashed numbered pass arrows; distance, mean speed and 95th-percentile speed per player; the heatmap and trails warped into the camera image with H, with the players kept on top |

![heatmaps, trails + pass map, running stats](docs/play_heatmaps.jpg)

![heatmap and recent trails painted on the floor of the camera view](docs/play_broadcast.jpg)

### Test clips

No openly licensed fixed-camera game footage with ground truth was available,
so `courtview/play.py` simulates possessions with exact ground truth: the
attack brings the ball up, spreads to spots around the basket, sways around
them, cuts to the rim and refills, passes and shoots; each defender stays
between their man and the basket and sags off away from the ball. The frames are
rendered through a camera high in the stands with the same floor, crowd,
lighting and noise model as the photo scenes above. Each seed changes the
camera, floor and play.

### Accuracy (`python evaluate_tracking.py --seeds 8`)

20 s possessions at 10 fps, court calibrated automatically on the clean plate
of each clip, mean over 8 seeds:

| Measure | Result |
|---|---|
| Court calibration error | 0.03 m |
| Player position error, median / 95th percentile | 0.16 m / 0.90 m |
| Frames where a track follows its own player (< 0.75 m) | 80% (61-86% per clip) |
| Ball holder correct per frame | 74% |
| Passes found (right passer and receiver, within 1 s) | 25 of 50 (50%) |
| Pass detections that are correct | 25 of 38 (66%) |
| Distance covered per player, median error | 7% |

What this means for the graphics: the team heatmaps do not depend on which
track is which player, so they are reliable (median position error 0.16 m
against 1.1 m of smoothing). The per-player trails and stats are right for
about 80% of the time; when two team mates cross, their tracks can swap, and
the rest of both trails is then drawn under the wrong number. Passes are the
weakest part: a short pass between two overlapping players looks like a
hand-over and is not counted, and an identity swap near the ball can add a
false one. The figures above are from seed 1, one of the cleaner clips
(86% identity, 4 of 5 passes found); seed 0 is the hardest (61% identity, 1
of 7 passes).

## How to run

```bash
pip install -r requirements.txt

# 1) synthetic data with exact ground truth
python make_synthetic.py --court basketball --n 5 --out data/synthetic
python court_view.py data/synthetic/basketball_full_0000.jpg --court basketball

# 2) real photos (openly licensed, see below)
python download_samples.py
python evaluate_real.py                  # overlays + tactical views in outputs/real/

# 3) player heatmaps, trails and pass map on a simulated possession
python track_play.py --synthetic 1      # outputs/play/: heatmaps, trails, stats, overlay, play.mp4
python evaluate_tracking.py --seeds 8   # accuracy against ground truth
python track_play.py my_clip.mp4 --court basketball   # a clip from a fixed camera

# 4) any other photo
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

CC BY-SA images may be reused with attribution under the same licence;
each file page has the full terms.

## Limitations and next steps

### Next steps

* Learn the line mask instead of hand-tuning it (a small U-Net trained on the
  synthetic renderer, which already produces perfect masks), the usual fix
  for logos and wood grain.
* Use the centre circle / free-throw circles (ellipse fits) so half-court
  views with only one transverse line can be solved.
* Handle a panning broadcast camera: track H from frame to frame instead of
  assuming a fixed camera with one clean plate.
* Replace colour blobs with a person detector (bottom-centre of each box) and
  add appearance features (jersey numbers) to the tracker, which would cut
  the identity swaps between team mates.
* Detect passes from the ball's own trajectory (a Kalman filter on the ball)
  instead of from holder changes only.

### Limitations

* Automatic calibration is correct on 2 of 10 real photos (with a floor
  hint), against 30-80% on synthetic scenes. Real photos need either the
  floor hint plus clean line markings, or manual calibration.
* Court dimensions are the standard FIBA/NBA/FIFA-futsal ones, simplified
  (no restricted-area arcs, no futsal substitution zones). Non-standard
  courts need the template adjusted in `courtview/templates.py`.
* The heatmap/tracking extension is measured on simulated clips only. It
  assumes a fixed camera, players visible as solid team colours, and an
  orange ball; real footage with a moving camera, referees in other colours
  or shadows on the floor would need the changes listed above.
* Auto-mode thresholds were tuned on the synthetic renderer and the ten
  real photos above, so the real-photo result is not on held-out data.

## Project layout

```
court-tactical-view/
├── court_view.py          # CLI: photo -> overlay, top-down warp, tactical board (+ positions)
├── make_synthetic.py      # synthetic images + ground-truth JSON
├── evaluate.py            # accuracy on synthetic scenes
├── download_samples.py    # fetch the Wikimedia Commons photos
├── evaluate_real.py       # run on the real photos, compare with hand annotation
├── track_play.py          # clip -> tracked players -> heatmaps, trails, pass map, stats
├── evaluate_tracking.py   # tracking / pass accuracy on simulated possessions
├── make_figures.py        # regenerate docs/ figures
├── courtview/
│   ├── templates.py       # FIBA / NBA / futsal court models in metres
│   ├── lines.py           # floor mask, line mask, LSD/Hough, merging
│   ├── calibrate.py       # hypotheses, scoring, ICP refinement, error metric
│   ├── synth.py           # camera model + synthetic scene renderer
│   ├── render.py          # overlays, warps, tactical board
│   ├── play.py            # simulated possession + its camera frames
│   ├── tracking.py        # clean plate, team colours, detection, tracking, passes
│   ├── analytics.py       # heatmaps, trails, pass arrows, stats, floor overlay
│   └── pipeline.py        # glue used by the CLIs
├── samples/real_images.json
├── docs/                  # README figures (synthetic scenes, simulated play, CC0 photo)
└── tests/                 # pytest -q tests
```
