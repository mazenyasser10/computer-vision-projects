#!/usr/bin/env python3
"""Download real sample photos (not committed) into data/samples/.

All files come from the OpenCV repository at tag 4.12.0, licensed Apache-2.0
(https://github.com/opencv/opencv/blob/4.12.0/LICENSE). Total ~1 MB.

| file                         | what it is                                              |
|------------------------------|---------------------------------------------------------|
| singlemarkersoriginal.jpg    | real photo of six printed DICT_6X6_250 ArUco markers    |
| choriginal.jpg               | real photo of a printed ChArUco board (5x7, 6X6_250)    |
| chocclusion_original.jpg     | the same board partly covered by a hand (occlusion)     |
| tutorial_camera_params.yml   | intrinsics published with those tutorial photos         |
| box.png / box_in_scene.png   | a product box and a cluttered photo containing it       |
|                              | (classic planar image-target / homography test)         |
| left01..left14.jpg           | real 9x6 chessboard calibration photos (640x480)        |
"""
import sys
import urllib.request
from pathlib import Path

TAG = "4.12.0"
BASE = f"https://raw.githubusercontent.com/opencv/opencv/{TAG}"
FILES = {
    "singlemarkersoriginal.jpg": "doc/tutorials/objdetect/aruco_detection/images/singlemarkersoriginal.jpg",
    "choriginal.jpg": "doc/tutorials/objdetect/charuco_detection/images/choriginal.jpg",
    "chocclusion_original.jpg": "doc/tutorials/objdetect/charuco_detection/images/chocclusion_original.jpg",
    "tutorial_camera_params.yml": "samples/cpp/tutorial_code/objectDetection/tutorial_camera_params.yml",
    "box.png": "samples/data/box.png",
    "box_in_scene.png": "samples/data/box_in_scene.png",
    **{f"left{i:02d}.jpg": f"samples/data/left{i:02d}.jpg" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)},
}


def main(out="data/samples"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rel in FILES.items():
        dst = out / name
        if dst.exists():
            continue
        url = f"{BASE}/{rel}"
        print("fetch", url)
        try:
            urllib.request.urlretrieve(url, dst)
        except Exception as e:  # keep going; report at the end
            print(f"  failed: {e}", file=sys.stderr)
    print(f"{len(list(out.iterdir()))} files in {out}/  (source: OpenCV {TAG}, Apache-2.0)")


if __name__ == "__main__":
    main(*sys.argv[1:])
