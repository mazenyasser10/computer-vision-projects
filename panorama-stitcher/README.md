# Landmark & Campus Panorama Stitcher

CSE381 Computer Vision, Project 3 (Tier 1). Stitches a series of overlapping photos of an Egyptian landmark or the MSA campus into one wide panorama, using classical feature-based geometry rather than `cv2.Stitcher`.

## Pipeline

| Step | What happens | Where |
|------|--------------|-------|
| 1. Features | SIFT (default) or ORB keypoints and descriptors on each image | `panorama/features.py` |
| 2. Matching | Brute-force 2-NN matching + Lowe's ratio test (`d1 < 0.75·d2`) | `panorama/features.py` |
| 3. Homography | Normalised DLT + adaptive RANSAC, **written from scratch** (`--opencv-ransac` swaps in `cv2.findHomography` for comparison) | `panorama/homography.py` |
| 4. Ordering (stretch goal) | Every pair is matched; overlapping pairs pass the Brown & Lowe test `inliers > 8 + 0.3·matches`; a maximum spanning tree over inlier counts links the images; the tree centre is the reference frame | `panorama/ordering.py` |
| 5. Warping | **Inverse warping**: each canvas pixel is mapped back through `H⁻¹` and sampled bilinearly, so there are no holes. Optional cylindrical pre-projection for wide (>120°) panoramas | `panorama/warp.py` |
| 6. Blending | Multi-band (Laplacian pyramid, Burt & Adelson) by default; feathering (distance-to-border weights) and no blending as baselines | `panorama/blend.py` |

Works for **N ≥ 2 images in any order**: file names and input order are ignored, the left-to-right order is detected automatically, and images that don't overlap anything are reported and skipped.

## Results

| Set | Images | Mode | Detected order | Time |
|-----|--------|------|----------------|------|
| boat | 6 | cylindrical | boat1 → … → boat6 (correct) | ~5 s |
| newspaper | 4 | planar | newspaper4 → 3 → 2 → 1 | ~4 s |
| a | 3 | planar | a1 → a2 → a3 | ~1 s |
| budapest | 6 (2×3 grid) | planar | all attached | ~6 s |
| street | 5 | planar | S1 → S2 → S3 → S5 → S6 (correct) | ~2 s |
| weir | 3 | cylindrical | weir_1 → weir_2 → weir_3 (correct) | ~2 s |
| synthetic | 5, shuffled | planar | matches ground truth | ~2 s |

The boat set spans more than 180°, so planar mode refuses it with a clear message (the canvas would be ~23k × 8k px) and suggests `--cylindrical auto`. That is a good point to discuss in the report.

## How to run

### Setup

```bash
cd panorama-stitcher
pip install -r requirements.txt
```

### Usage

```bash
# 1. Get sample data (public OpenCV test sets, saved to data/, which git ignores)
python scripts/download_samples.py            # boat, budapest, newspaper, a, street, weir
python scripts/make_synthetic.py              # 5 shuffled synthetic views + ground truth

# 2. Stitch
python stitch.py data/samples/boat --cylindrical auto --crop -o outputs/boat.jpg
python stitch.py data/samples/newspaper -o outputs/newspaper.jpg -v
python stitch.py data/synthetic -o outputs/synthetic.jpg     # check order vs ground_truth.json

# 3. Report figures
python scripts/compare_blending.py data/samples/boat --cylindrical auto   # none vs feather vs multiband
python stitch.py data/samples/a --debug outputs/debug                     # inlier match drawings
```

Useful flags: `--detector orb`, `--blend feather|none`, `--ratio`, `--ransac-thresh`, `--max-dim` (working resolution, default 1600 px), `--cylindrical <focal px | auto>`, `--crop`, `-v` (prints match/inlier counts for every pair).

`--cylindrical auto` guesses the focal length as 0.75 × image width, which fits a typical phone main camera (~26 mm equivalent) in landscape. If straight lines bend, pass a focal length in pixels instead.

### Tests

```bash
python -m pytest -q tests
```

Covers exact DLT recovery, RANSAC with 40% outliers, order recovery from shuffled input with both blenders, ORB, and dropping an unrelated image.

## Data and licences

All sets below are real hand-held photo series, fetched by `scripts/download_samples.py` into `data/samples/` (git-ignored, never committed).

| Set | Source | License |
|-----|--------|---------|
| boat, budapest, newspaper, a | [opencv/opencv_extra](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching) test data | OpenCV test data (Apache-2.0 repo) |
| street | [kushalvyas/Python-Multiple-Image-Stitching](https://github.com/kushalvyas/Python-Multiple-Image-Stitching) `images/` | no license file found: use for local testing only, don't redistribute |
| weir | [OpenStitching/stitching_tutorial](https://github.com/OpenStitching/stitching_tutorial) `imgs/` | no license file found: use for local testing only, don't redistribute |

I could not find an openly licensed **Egyptian** photo series that could be downloaded automatically: Wikimedia Commons has stitched panoramas of Giza and the Cairo Citadel (and a 4-part 19th-century "Panorama von der zweiten Pyramide" series from the NYPL), but its servers rate-limited automated downloads. The `street` set is the closest stand-in for a campus scene; your own MSA/landmark photos (below) remain the real test.

## What to capture yourself

The brief asks for self-captured photo series. Suggested shoot list, 3 to 4 series:

1. **MSA campus main building / courtyard**: 6 to 8 photos, a horizontal sweep.
2. **An Egyptian landmark** (e.g. Cairo Citadel, Al-Azhar Park skyline, the Nile corniche, or the Pyramids plateau): 5 to 8 photos.
3. **One indoor or close-range scene** (lecture hall, library): 4 to 5 photos, which shows the parallax limits.
4. *(optional)* **A 2-row grid** of a large facade to show non-linear (2-D) ordering.

How to shoot so it stitches well:

- **~40% overlap** between neighbouring shots (as in the brief). More overlap is fine; less than 25% often fails.
- **Rotate the phone around itself, don't walk sideways.** Pivoting about the lens avoids parallax, which no homography can fix.
- **Lock exposure and focus** (long-press on the subject in the iPhone/Android camera app) so brightness doesn't jump between frames.
- Keep the phone level, landscape orientation, no zoom, no "Live"/HDR motion effects.
- Avoid people/cars moving through overlap areas (they cause ghosts), and plain sky or blank walls (no features).
- Put each series in its own folder, e.g. `data/campus_courtyard/`, and run `python stitch.py data/campus_courtyard --cylindrical auto --crop`.

`data/` and `outputs/` are git-ignored, so the photos stay off GitHub. Add a downscaled final panorama to a `docs/` folder if you want it shown in this README.

## Limitations and next steps

- No **bundle adjustment**: homographies are chained along the spanning tree, so error accumulates on long sequences.
- No **exposure/gain compensation**: multi-band hides most brightness differences, but strong auto-exposure changes still show in the sky. Locking exposure while shooting avoids it.
- No **seam finding** (graph-cut): seams follow the distance-to-border weight, so a moving person in an overlap can still be cut in half.
- Planar mode is limited to roughly 120°; use cylindrical mode beyond that.
- Pairwise matching is O(N²); fine for ≤ 20 images.

## Project layout

```
panorama-stitcher/
├── panorama/
│   ├── features.py     # keypoints and matching
│   ├── homography.py   # RANSAC homography
│   ├── ordering.py     # image ordering for unordered sets
│   ├── warp.py         # warping onto the panorama canvas
│   ├── blend.py        # blending methods
│   └── pipeline.py     # end-to-end stitching
├── stitch.py           # command-line entry point
├── scripts/            # sample download, synthetic sets, blending comparison
└── tests/
```

## References

- M. Brown and D. Lowe, "Automatic Panoramic Image Stitching using Invariant Features", IJCV 2007.
- P. Burt and E. Adelson, "A Multiresolution Spline with Application to Image Mosaics", ACM ToG 1983.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, ch. 8 (image alignment and stitching).
