"""Download the real street-scene clip used by flow_heatmap.py into data/videos/.

The clip is `vtest.avi` from OpenCV's sample data (768x576, 10 fps, 79 s): an
elevated view of a university campus crossing with people walking through it.
It comes from the PETS 2009 benchmark (University of Reading), which provides
the footage for research use; OpenCV redistributes it in samples/data.

    python scripts/download_demo_video.py
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/vtest.avi"
SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"
DEST = ROOT / "data" / "videos" / "vtest.avi"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        DEST.unlink()
        raise SystemExit(f"checksum mismatch ({digest}); file removed, try again")
    print(f"ok: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
