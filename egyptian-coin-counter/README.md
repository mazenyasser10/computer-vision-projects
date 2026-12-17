# Egyptian Coin Counter & Sorter

Count and classify scattered Egyptian coins from a single overhead photo, then add up their value.
The total can also be shown in US dollars and euros, and a timed "count your change" game pits a
player against the counter.
CSE381 Computer Vision, Project 4 (Tier 1).

![Synthetic demo: input on the left, result on the right](docs/demo.jpg)

*The demo image is synthetic. See [Data and licences](#data-and-licences) for the real coin
photos from the internet.*

## Pipeline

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

Two clean-up steps came from testing on real photos. On a real coin, the relief (digits, portraits,
the 1 EGP's inner ring) makes HoughCircles fire inside the coin. So every circle must have a clear
coin/background edge on at least half of its rays, and a circle that sits mostly on top of a
larger one is dropped, since coins on a table never overlap like that.

**No marker?** `--auto-scale` takes the scale from gold and bimetal coins alone, whose colour
names them. It needs at least one such coin. Otherwise coins are detected but left unclassified.

| Coin  | Diameter | Colour class | Value    |
|-------|----------|--------------|----------|
| 10 PT | 19 mm    | silver*      | 0.10 EGP |
| 25 PT | 21 mm    | silver       | 0.25 EGP |
| 50 PT | 23 mm    | gold         | 0.50 EGP |
| 1 EGP | 25 mm    | bimetal (silver ring, gold centre) | 1.00 EGP |

Diameters are from the current series as listed on Wikipedia's Egyptian pound page.
The 25 PT, 50 PT and 1 EGP colours were checked on real photos of the 2005–2008 coins. \*The
10 PT coin (2008, nickel-plated steel) is silver according to coin catalogues; the only real
10 PT photo used here shows an older mint. The 5 PT and 20 PT coins are left out because they
are rarely seen now. The table lives in `coin_counter/denominations.py`. If a colour class turns out not to be
unique, the rescale step switches itself off.

## Results

Synthetic scenes:

| Set | Method | Detection P / R | Denomination acc. | Exact total |
|-----|--------|-----------------|-------------------|-------------|
| 30 images, accurate marker | size only | 1.00 / 1.00 | 0.993 | 28/30 |
| | size + colour | 1.00 / 1.00 | 0.997 | 29/30 |
| 50 images, marker scale ±6% | size only | 1.00 / 1.00 | 0.806 | 25/50 |
| | size + colour | 1.00 / 1.00 | **0.984** | **44/50** |

Scenes built from **real coin photos**: 11 coins (all four denominations, both faces) are cut
out of 7 openly licensed Commons photos and pasted into overhead scenes at their true diameters,
with a marker, lighting and noise (see [Data and licences](#data-and-licences)). 40 scenes per row:

| Set | Method | Detection P / R | Denomination acc. | Exact total |
|-----|--------|-----------------|-------------------|-------------|
| 40 scenes, real coin crops, accurate marker | size only | 1.00 / 0.99 | **0.986** | 31/40 |
| | size + colour | 1.00 / 0.99 | 0.983 | **33/40** |
| 40 scenes, real coin crops, marker scale ±6% | size only | 1.00 / 0.98 | 0.753 | 11/40 |
| | size + colour | 1.00 / 0.98 | **0.947** | **27/40** |

![Scene built from real coin photos and the counter's output](docs/real_crops_example.jpg)

*One of the real-crop scenes (left) and the result (right), with the colour check on. All 15
coins are found, but two of the three 25 PT coins are read as 10 PT (both are silver and differ by
2 mm), so the total is 7.45 EGP instead of 7.75 EGP.
Coin images: Wikimedia Commons, CC BY-SA 3.0/4.0 (authors listed in `samples/real_manifest.json`);
this figure is shared under CC BY-SA 4.0.*

![Another real-crop scene where every coin is read correctly](docs/real_crops_correct.jpg)

*A scene where all 15 coins are read correctly (5 × 10 PT, 2 × 25 PT, 3 × 50 PT, 5 × 1 EGP =
7.50 EGP), including two touching 50 PT coins. 33 of the 40 scenes come out exactly right like
this one. Same
image sources and licence as above.*

What the two tables show:

- With synthetic coins and an accurate marker, size alone almost always works.
- **Real coin crops are measured as accurately as synthetic ones** when the marker is right:
  size alone gets 0.986, and colour adds nothing there. The remaining errors are a few coins missed
  by the detector and some 25 PT coins read as 10 PT.
- **A mis-scaled marker is where colour matters** (0.75 → 0.95 with a ±6 % marker error).
  Neighbouring denominations differ by only 2 mm (about 9 %), so a 6 % scale error pushes many coins
  into the next class by size, and most of those confusions are between a silver and a gold coin
  (25 PT vs 50 PT, 50 PT vs 1 EGP), which colour separates. The leftover errors are mostly
  10 PT ↔ 25 PT, which are both silver.
- Exact totals are lower than coin accuracy, because one wrong or missed coin out of 10–15 spoils
  the total. Fully real overhead photos with glare, worn coins and real shadows would be harder still.

## How to run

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
python count_coins.py photo.jpg --convert USD,EUR # also give the total in dollars and euros

# 3. Play the change-counting game (or double-click play_change_game.bat on Windows).
python change_game_gui.py
```

Each image gets `outputs/<name>_annotated.jpg` and `outputs/<name>_result.json` (per-coin
diameter, colour and denomination, counts and total).

### Tests

```bash
python -m pytest -q tests
```

## Currency conversion and the "count your change" game

Two additions build on the counter's output.

### EGP total in dollars and euros

`--convert USD,EUR` adds the total in other currencies to the printout and to the JSON result:

```
photo.jpg: 15 coins (6 x 10 PT, 2 x 25 PT, 3 x 50 PT, 4 x 1 EGP) = 6.60 EGP = $0.12 USD = €0.11 EUR
```

`coin_counter/currency.py` gets the rates in this order:

1. rates saved on disk in the last 24 hours (`~/.cache/egyptian-coin-counter/rates.json`)
2. a live request to the free ExchangeRate-API endpoint (`open.er-api.com`, no key), which is
   then saved to that file
3. older saved rates, if the network is down
4. rates built into the code (1 USD = 54.28 EGP, 1 EUR = 57.95 EGP, from exchange-rates.org on
   2026-12-17)

The output always says which source was used and how old the rates are. `--offline-rates` skips
the network. The tests cover all four paths with a fake network, so they run offline.

### Count your change

![A round of the game: the shop counter (left) and the reveal with the counter's reading (right)](docs/change_game.jpg)

`change_game.py` turns the pipeline into a game. Each round is a shop scene: you buy something
(koshary, a metro ticket, a cup of tea at the ahwa...), pay with a banknote, and the cashier puts
your change on the counter. Before the timer runs out you type how much is on the table and
whether you got the right change. About a third of the cashiers are dishonest and keep back
25 PT, 50 PT or 1 EGP, so you have to work out what you were owed from the price as well.

- **Scoring:** 100 points for the exact amount, up to 50 for speed, and 50 for calling the
  cashier honest or dishonest correctly. Late answers score nothing.
- **The rival:** the coin counter reads the same image and plays every round. It answers in
  well under a second, so it gets no speed bonus. Its reading and annotated image are shown after
  each round, so the game also shows when the computer vision gets a coin wrong.
- **Levels:** easy (3–6 coins, 20 s), medium (6–10 coins, 25 s), hard (10–15 coins, 30 s).
- **Scenes:** new synthetic scenes are drawn for each round. `--scenes data/real_composites`
  plays on the scenes built from real coin photos instead, which are harder for both players.
- The amount on the table is also shown in USD and EUR.

**Playing it:** the game has a window version with buttons and a live timer:

![The game window after a round: the counter's reading, the score and the Next round button](docs/change_game_window.jpg)

- **Windows:** download the repository (green **Code** button → **Download ZIP**, then
  **Extract All**), open `egyptian-coin-counter` and double-click `play_change_game.bat`. If Windows
  shows "Windows protected your PC", click **More info** → **Run anyway**.
- **macOS:** double-click `play_change_game.command`. **Linux:** run `./play_change_game.command`.

The first launch creates a private Python environment in `.venv` and installs the packages from
`requirements.txt` (about a minute, needs internet). Later launches open the game at once. Only
Python 3 has to be installed beforehand (from python.org; on Windows tick "Add python.exe to
PATH"; on Linux the `python3-tk` package is also needed). `python change_game_gui.py` starts
the same window directly.

The terminal version takes the same options as the rest of the project:

```bash
python change_game.py                         # 5 rounds, medium
python change_game.py --level hard --rounds 8
python change_game.py --scenes data/real_composites
python change_game.py --no-window             # no GUI: each round is saved as a JPEG to open
```

The rules (story, short-changing, scoring, answer parsing such as `7,50` or `750 pt`) are in
`coin_counter/game.py` and are tested separately from the terminal interface.

## Data and licences

### Real photos from the internet (Wikimedia Commons)

`samples/real_manifest.json` lists 12 openly licensed photos of Egyptian coins on Wikimedia Commons
(CC BY / CC BY-SA / public domain). For each one it records the author, the licence, a link and the
coins shown. The images themselves are not committed. Download them with:

```bash
python tools/download_real_samples.py         # -> data/real_web/ + ATTRIBUTION.md
```

Most of them are close-ups of a single coin with no scale, so they can't test the full pipeline on
their own. `tools/make_real_composites.py` cuts the labelled coins out and pastes the **real coin
crops** into overhead scenes, at their true diameters and with a marker, so `evaluate.py` can score
them:

```bash
python tools/make_real_composites.py --n 40 --out data/real_composites
python tools/make_real_composites.py --n 40 --calib-error 0.06 --seed 1 --out data/real_composites_hard
python evaluate.py data/real_composites
python evaluate.py data/real_composites_hard
```

The unlabelled multi-coin photos (`coins: null` in the manifest) are for eyeballing detection,
e.g. `python count_coins.py data/real_web --auto-scale`.

9 of the 12 photos were used for this report (the other 3 were rate-limited by Wikimedia). 7 of
them give the 11 labelled crops above. `01_1EGP.jpg` shows a coin standing on edge, and
`08_Egyptian_coin_panoramio.jpg` a coin at a steep angle, so the crop extractor skips both.

### Synthetic scenes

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

## Limitations and next steps

- **No fully real overhead photo with ground truth was evaluated.** No openly licensed set of
  overhead photos of mixed Egyptian coins with a scale reference exists, so the real-data rows
  paste real coin crops into rendered scenes. Real glare, shadows and wear are therefore only
  partly tested.
- 10 PT and 25 PT are both silver, so the colour check cannot separate them; a wrong marker scale
  confuses them. Texture or relief features (see below) would be needed.
- Assumes an overhead view. Strong tilt makes coins elliptical, and HoughCircles misses them.
- Stacked or overlapping coins are not handled (only touching ones are).
- The background must be plain, and colour-only separation needs neutral-ish lighting. The marker
  white balance helps.
- The colour check uses saturation only. A worn brass coin under yellow light could pass as gold
  or silver. Texture features (e.g. LBP on the relief) would be the next step.

## Project layout

```
coin_counter/
  calibration.py   # ArUco px/mm calibration
  denominations.py # coin table: diameters, colours, values
  pipeline.py      # detection, radius refinement, colour check, classification, annotation
  currency.py      # EGP -> USD/EUR with live rate, disk cache and offline fallback
  game.py          # rules and scoring of the "count your change" game
count_coins.py     # CLI
change_game.py     # the game in the terminal
change_game_gui.py # the game in a window
play_change_game.bat / play_change_game.command  # double-click launchers
evaluate.py        # metrics vs ground truth, size-only vs size+colour
tools/make_marker.py, tools/make_synthetic.py
tools/download_real_samples.py, tools/make_real_composites.py
samples/real_manifest.json  # Wikimedia Commons sources, licences, labels
tests/
```
