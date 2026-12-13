#!/usr/bin/env python3
"""Download the public test clips used in the README (Intel IoT DevKit sample videos).

Licence: CC BY 4.0, (c) Intel Corporation, https://github.com/intel-iot-devkit/sample-videos
Pinned to commit 5797889 and checked by SHA-256.

    python scripts/download_videos.py            # -> data/videos/*.mp4  (~9 MB)
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "57978890822836f2b4743852f04f62fc511757e4"
BASE = f"https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/{COMMIT}/"
FILES = {
    # overhead camera above a car-park lane, 768x432 @ 12.5 fps, 30 s, 4 cars
    "car-detection.mp4": "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34",
    # same site, cars plus a cyclist and pedestrians: shows what MOG2 can't tell apart
    "person-bicycle-car-detection.mp4": "452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef",
}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/videos")
    out.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        dst = out / name
        if not dst.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE + name, dst)
        digest = hashlib.sha256(dst.read_bytes()).hexdigest()
        if digest != sha:
            dst.unlink()
            sys.exit(f"checksum mismatch for {name}")
        print(f"ok {dst}")


if __name__ == "__main__":
    main()
