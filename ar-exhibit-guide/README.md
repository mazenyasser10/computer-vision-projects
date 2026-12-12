# AR Museum & Campus Exhibit Guide

CSE381 capstone catalog, **Project 12** (Tier 2). Point a camera at a printed marker next to an exhibit (a museum label, a campus building sign) and an info card appears, anchored to the marker in 3D.

![Real photo: six printed ArUco markers, each one tagged with its exhibit](docs/real_single_markers.jpg)

Pipeline, as in the brief:

1. **One-time camera calibration** with a printed ChArUco board (or a classic chessboard), `calibrate.py`.
2. **Detect a known planar marker**, two kinds:
   - **ArUco** codes (`cv2.aruco`, sub-pixel corner refinement).
   - **A custom printed marker via homography**: any textured poster or label. ORB features, ratio test, RANSAC homography, then pose (`ar_guide/planar_target.py`).
3. **solvePnP for pose**. IPPE (`SOLVEPNP_IPPE_SQUARE`) returns *both* solutions of the planar pose ambiguity, followed by an LM refine.
4. **Render a 2D info overlay anchored to the marker** (`ar_guide/overlay.py`). The card is drawn in the marker's plane with the estimated pose, so it sticks to the wall. When the marker is small or seen at a steep angle, it switches to a readable screen-aligned tag.
5. **Stretch goal, multiple distinct markers**: each id or image target triggers its own content from `exhibits.json`, so you can edit the content without touching code.

Beyond the brief:

- **Flip-free tracking** (`PoseTracker`). Small or distant markers seen head-on have two near-equal pose solutions, and the overlay flickers between them. The tracker keeps the solution closest to the previous frame, smooths with a quaternion EMA, and holds a marker for a few frames when it drops out.
- **Coplanar consensus** (`--coplanar`). When several markers share one wall or table, each marker takes the IPPE solution that agrees with the majority normal. On a real photo this fixes all 4 flipped markers out of 17 (see below).
- **Synthetic test footage with ground truth** (`ar_guide/synthetic.py`). A virtual exhibit wall is rendered from a moving camera, so pose error can be *measured* and not only eyeballed.

## Quick start

```bash
pip install -r requirements.txt

python make_markers.py                 # markers/aruco_markers.pdf, charuco_board.pdf (print at 100%)
python download_samples.py             # ~1 MB of real sample photos into data/samples/ (not committed)

# AR on real photos
python run_guide.py --images "data/samples/singlemarkersoriginal.jpg" \
    --calib data/samples/tutorial_camera_params.yml --exhibits exhibits_opencv_samples.json \
    --coplanar --out outputs/real
python run_guide.py --images "data/samples/box_in_scene.png" --exhibits exhibits_opencv_samples.json --out outputs/real

# AR on a synthetic walk past an exhibit wall
python run_guide.py --synthetic --out outputs/synthetic_demo.mp4

# Your own camera, live
python calibrate.py --video my_charuco_clip.mp4 --out camera.json
python run_guide.py --camera 0 --calib camera.json --show          # --debug draws axes + distances

python evaluate.py                     # writes docs/results.md
python -m pytest tests
```

## Real sample data (from the internet)

`download_samples.py` fetches openly licensed photos from the **OpenCV repository, tag 4.12.0, Apache-2.0** ([LICENSE](https://github.com/opencv/opencv/blob/4.12.0/LICENSE)). They are downloaded, not committed. The images in `docs/` that come from these photos are processed outputs of them, credited to OpenCV under the same license.

| File | Source path in opencv/opencv | Used for |
|---|---|---|
| `singlemarkersoriginal.jpg` | `doc/tutorials/objdetect/aruco_detection/images/` | real ArUco photo (six DICT_6X6_250 markers on paper) |
| `choriginal.jpg`, `chocclusion_original.jpg` | `doc/tutorials/objdetect/charuco_detection/images/` | real ChArUco board, with and without a hand covering it: pose consistency check |
| `tutorial_camera_params.yml` | `samples/cpp/tutorial_code/objectDetection/` | intrinsics published with those tutorial photos |
| `box.png`, `box_in_scene.png` | `samples/data/` | custom image target found by homography in a cluttered real scene |
| `left01..14.jpg` (13 files) | `samples/data/` | real 9x6 chessboard calibration photos |

I looked for openly licensed *video* of ArUco markers in museums or on campuses and found nothing usable that this environment could download. Your own footage (below) fills that gap.

![Real box photo: the product box itself is the marker](docs/real_image_target.jpg)

## Results

Full tables are in [docs/results.md](docs/results.md). Regenerate them with `python evaluate.py`.

**Synthetic, with exact ground truth** (10 cm marker, 1280x720, 65° HFOV, sensor noise, blur, JPEG):

- Up to 1.5 m: the marker is detected in 100% of frames, rotation error is ≤ 1.3° and translation error is ≤ 0.7% of the distance.
- At 2.5 m: still 92-100% detected, translation error ≤ 1.6%.
- At 3.5 m: a 10 cm marker is only ~29 px wide, and head-on views flip in 67% of single frames. That is the IPPE ambiguity, and the tracker exists to handle it. For readings across a corridor, print 15-20 cm markers.
- Jitter on a static marker at 2.5 m: the tracker halves the translation jitter (0.49 → 0.25 mm std head-on) and removed the one flip seen at 40°.

**Real photos** (OpenCV samples):

- Calibration on the 13 real chessboard photos gives **0.41 px RMS**.
- ChArUco photo, single-marker pose against the pose of the whole board (24 corners): the median normal disagreement is 5.4°, with **4 of 17 markers flipped**. With `--coplanar` it drops to 3.3° and **0 flipped**. With the hand occluding the board: 4.2° → 3.4°, 2 → 0 flipped.
- The median marker-centre offset is 13-20 mm at roughly 0.5 m. The board's own reprojection error is 1.1-1.4 px, which suggests the published intrinsics don't exactly match the camera that took the photo, or the printed size differs. Your own calibration should do better.
- Single-markers photo: 6/6 markers detected, median reprojection error 0.11 px.

![Real ChArUco photo: per-marker flips (red) fixed by coplanar consensus](docs/real_charuco_flip_fix.jpg)

![Synthetic exhibit wall walkthrough](docs/synthetic_walkthrough.jpg)

## What Mazen should capture (self-captured data from the brief)

1. **Print** `markers/aruco_markers.pdf` and `markers/charuco_board.pdf` at **100% / actual size**. Measure the black square with a ruler and put the measured value in `exhibits.json` (`marker_length_m`). A 5% size error becomes a 5% distance error.
2. **Calibration clip** (one per phone and resolution): 20-30 s of the ChArUco board taped flat to a table. Tilt the phone in every direction and get the board into the corners of the frame. Lock focus if you can. Then run `python calibrate.py --video calib.mp4 --out camera.json`. Aim for RMS < 0.5 px.
3. **Campus footage**: stick markers next to 3-5 real exhibits (lab door signs, notice boards, a building facade sign), then record 30-60 s walk-past videos at the same resolution as the calibration. Vary:
   - distance: 0.5, 1, 2 and 3 m
   - angle: straight on, 30°, 60°
   - lighting: indoor, outdoor shade, direct sun (glare on glossy paper is the main failure; matte paper helps)
   - a person walking in front (occlusion)
4. **Optional image target**: a flat, well-textured photo or scan of a real exhibit label or poster. Add it under `image_targets` in `exhibits.json` with its printed width.
5. **Optional ground truth**: put a marker at a tape-measured distance (1 m, 2 m) and record a few seconds from straight on. Use `--debug` to read off the distance and report the error.

Then run `python run_guide.py --video walk.mp4 --calib camera.json --out outputs/walk_ar.mp4 --debug` for the Week 15 demo.

## Layout

```
ar-exhibit-guide/
├── ar_guide/
│   ├── calibration.py    # ChArUco / chessboard calibration, CameraModel (JSON), OpenCV YAML loader
│   ├── pose.py           # ArUco detection, IPPE solvePnP, PoseTracker, coplanar consensus
│   ├── planar_target.py  # custom printed marker: ORB + RANSAC homography + PnP
│   ├── overlay.py        # info card in the marker plane / billboard tag
│   ├── content.py        # exhibits.json loader
│   ├── markers.py        # print-ready markers, ChArUco board, sample image target
│   └── synthetic.py      # virtual exhibit wall renderer with ground-truth poses
├── make_markers.py  calibrate.py  run_guide.py  evaluate.py  download_samples.py
├── exhibits.json                 # demo content (ids 0-2 + image target), placeholder text
├── exhibits_opencv_samples.json  # content for the real OpenCV sample photos
├── markers/                      # generated printables (regenerate with make_markers.py)
├── docs/                         # result images + results.md
└── tests/
```

## Assumptions and open questions (guesses are marked)

- **Dictionary `DICT_5X5_100`, 10 cm markers (my guess).** 5x5 is a good balance between detection range and robustness to false ids. Let me know if the course expects 6x6 or AprilTag.
- **ChArUco calibration board: 7x5 squares of 35 mm** so it fits on A4. If you have a different board, `calibrate.py --square-mm` changes the size.
- **The exhibit text is placeholder.** Swap in real campus content. Hershey fonts are ASCII only. Arabic labels would need a TTF renderer (Pillow + `arabic-reshaper` + `python-bidi`). That is easy to add if you want bilingual cards.
- **For the real sample photos, the marker sizes (0.05 m single markers, 0.04/0.02 m ChArUco) and the intrinsics are the OpenCV tutorial's published values.** They are not measured, so absolute distances on those photos are approximate. Rotation and consistency results do not depend on them.
- The synthetic renderer uses a distortion-free pinhole camera. Real lenses are covered by calibration.
- The brief says 2 people. The split is in [Possible team split](#possible-team-split).

## Possible team split

- **Person A**: calibration, marker printing, data capture, evaluation (calibration, pose, `evaluate.py`).
- **Person B**: overlay/UX, exhibit content, image targets, live demo (overlay, content, planar target, `run_guide.py`).

## References

- S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial markers under occlusion", *Pattern Recognition*, 2014 (ArUco).
- T. Collins and A. Bartoli, "Infinitesimal Plane-Based Pose Estimation", *IJCV*, 2014 (IPPE).
- Z. Zhang, "A flexible new technique for camera calibration", *IEEE TPAMI*, 2000.
- OpenCV tutorials: ArUco detection, ChArUco detection, camera calibration.
