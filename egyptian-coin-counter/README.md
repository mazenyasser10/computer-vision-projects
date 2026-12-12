# Egyptian Coin Counter & Sorter

Count and classify scattered Egyptian coins from a single overhead photo, then add up their value.
CSE381 Computer Vision, Project 4 (Tier 1).

![Synthetic demo: input on the left, result on the right](docs/demo.jpg)

*The demo image is synthetic (see [Data](#data)). Real photos still need to be captured.*

## How it works

The pipeline follows the brief: Gaussian blur → HoughCircles → radius-based denomination binning
calibrated against a reference object → total value. On top of that it adds the stretch goal,
a colour check for coins of similar size.

1. **Calibration.** A printed ArUco marker (DICT_4X4_50, 40 mm by default) sits in the frame.
   Its side length in pixels gives `px_per_mm`. You can also skip it with `--px-per-mm`.
2. **Contrast image.** Plain grayscale fails for silver coins on a light grey sheet, because both
   have the same brightness. Instead, every pixel gets its CIE Lab distance from the background
   colour (the image median), with the marker painted out first.
3. **Detection.** Gaussian blur, then `cv2.HoughCircles`, with the radius range taken from the
   smallest and largest coin in mm × `px_per_mm`. Circles on the marker and overlapping
   duplicates are dropped.
4. **Sub-pixel radius.** Hough radii are quantised and biased by blur. Telling 19 mm from 21 mm
   needs better than 1 mm, so each circle is refined: along 72 rays it takes the outermost strong
   edge, then fits a circle by least squares and trims outliers (rays that hit a touching coin).
5. **Colour check (stretch goal).** The image is white-balanced on the marker's white paper.
   Then the HSV saturation of the coin's centre (0–0.45 r) and ring (0.70–0.90 r) sorts it as
   `silver`, `gold` (brass) or `bimetal` (centre and ring differ).
6. **Classification.** Nearest diameter within ±1.6 mm, preferring a denomination whose colour
   matches.
7. **Colour-anchored rescale.** Gold (50 PT) and bimetal (1 EGP) coins are identified by colour
   alone. When ≥2 are present, their known diameters re-estimate `px_per_mm`. That fixes a badly
   printed marker or a slightly tilted camera, which also helps sort the silver 10 / 25 PT coins.
   It is only trusted within 10% of the marker scale.
8. **Total.** Count per denomination and sum the values.

| Coin  | Diameter | Colour class | Value    |
|-------|----------|--------------|----------|
| 10 PT | 19 mm    | silver*      | 0.10 EGP |
| 25 PT | 21 mm    | silver*      | 0.25 EGP |
| 50 PT | 23 mm    | gold*        | 0.50 EGP |
| 1 EGP | 25 mm    | bimetal      | 1.00 EGP |

Diameters are from the current series as listed on Wikipedia's Egyptian pound page.
\*The colour classes are my best guess for the 2007–2008 coins and need checking against real
coins. The 5 PT and 20 PT coins are left out because they are rarely seen now. Edit
`coin_counter/denominations.py` to change any of this. If a colour class turns out not to be
unique, the rescale step switches itself off.

## Usage

```bash
pip install -r requirements.txt

# 1. Print the reference marker at 100% scale (NOT "fit to page"),
#    then measure the black square with a ruler.
python tools/make_marker.py --mm 40 --out marker_40mm.png

# 2. Count coins in a photo, or in a whole folder.
python count_coins.py photo.jpg --marker-mm 40
python count_coins.py photos/ --out outputs/
python count_coins.py photo.jpg --px-per-mm 4.2   # no marker, scale already known
python count_coins.py photo.jpg --no-color        # size-only baseline
```

Each image gets `outputs/<name>_annotated.jpg` and `outputs/<name>_result.json` (per-coin
diameter, colour and denomination, counts and total).

## Data

`tools/make_synthetic.py` draws realistic-ish overhead scenes with ground truth:

- four background colours, an uneven light gradient and sensor noise
- a printed marker, with coins at their true diameters
- metallic shading, a rim, a relief digit and soft shadows
- 30% of coins placed touching another coin

`--calib-error` mis-scales the marker to simulate printer scaling or camera tilt.

```bash
python tools/make_synthetic.py --out data/synthetic --n 30
python tools/make_synthetic.py --out data/synthetic_hard --n 50 --calib-error 0.06
python evaluate.py data/synthetic_hard
```

### Photos to capture (TODO, Mazen)

Real data is what the brief asks for. Please capture about **40 photos** with a phone held parallel
to the table (overhead), and save each one with a ground-truth JSON next to it (format at the top of
`evaluate.py`):

- [ ] **Reference marker** printed at 100% in every shot, measured with a ruler.
- [ ] **Plain backgrounds:** at least a white A3 sheet, a dark/black cloth, and one mid-grey or
      coloured surface (about 10 photos each).
- [ ] **Varied counts:** 1, 3–5, 8–12 and 15+ coins.
- [ ] **Arrangements:** spread out, touching in pairs, and a tight cluster (coins touching but not
      stacked).
- [ ] **Every denomination**, both faces (obverse and reverse), and old and new mintings if you
      have them.
- [ ] **Lighting:** daylight by a window, indoor ceiling light, and one harsh lamp from the side
      (glare and shadows).
- [ ] **A few hard cases:** slight camera tilt (about 10°), a worn or dirty coin, and one
      non-coin round object (a button or washer) to test false positives.
- [ ] **Calipers or ruler check** of one coin of each denomination, to confirm the table above
      (especially 10 PT vs 25 PT, and the colours).

Keep the photos in `data/real/` (git-ignored). They are not committed.

## Results (synthetic data, 2026-12-12)

| Set | Method | Detection P / R | Denomination acc. | Exact total |
|-----|--------|-----------------|-------------------|-------------|
| 30 images, accurate marker | size only | 1.00 / 1.00 | 0.993 | 28/30 |
| | size + colour | 1.00 / 1.00 | 0.997 | 29/30 |
| 50 images, marker scale ±6% | size only | 1.00 / 1.00 | 0.806 | 25/50 |
| | size + colour | 1.00 / 1.00 | **0.984** | **44/50** |

With an accurate marker, size alone almost always works. The colour check pays off when the
calibration is off by a few percent, which is common with phone photos and home printers.
Expect lower numbers on real photos: glare, worn coins and real shadows are harder than this
synthetic data.

## Known limitations

- Assumes an overhead view. Strong tilt makes coins elliptical, and HoughCircles misses them.
- Stacked or overlapping coins are not handled (only touching ones are).
- The background must be plain, and colour-only separation needs neutral-ish lighting. The marker
  white balance helps.
- The colour check uses saturation only. A worn brass coin under yellow light could pass as gold
  or silver. Texture features (e.g. LBP on the relief) would be the next step.

## Tests

```bash
python -m pytest -q tests
```

## Layout

```
coin_counter/
  calibration.py   # ArUco px/mm calibration
  denominations.py # coin table (edit me after measuring real coins)
  pipeline.py      # detection, radius refinement, colour check, classification, annotation
count_coins.py     # CLI
evaluate.py        # metrics vs ground truth, size-only vs size+colour
tools/make_marker.py, tools/make_synthetic.py
tests/
```
