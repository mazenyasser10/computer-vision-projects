"""Rebuild the files in ``samples/`` from their original internet sources.

Run from the ``isp-demo`` folder:

    python scripts/make_samples.py              # everything
    python scripts/make_samples.py --keep-nef   # also keep the full 10 MB NEF in data/

Sources (all public domain / CC0, see README.md):
* ISS030-E-122639.NEF - NASA photo of an aurora taken from the International
  Space Station with a Nikon D3S, as shipped in the rawpy test suite.
* coffee, chelsea, astronaut, rocket - the scikit-image sample photos.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
NEF_URL = "https://raw.githubusercontent.com/letmaik/rawpy/main/test/iss030e122639.NEF"

sys.path.insert(0, str(ROOT))
from isp.pipeline import ccm_from_xyz2cam  # noqa: E402


def bayer_downscale(raw: np.ndarray, factor: int) -> np.ndarray:
    """Shrink a Bayer mosaic while keeping it a valid Bayer mosaic.

    Each of the four CFA sub-planes is area-averaged separately, then the
    planes are interleaved again. The result looks like a lower resolution
    sensor of the same type (with lower noise from the averaging).
    """
    h, w = raw.shape
    h, w = h - h % (2 * factor), w - w % (2 * factor)
    raw = raw[:h, :w].astype(np.float32)
    out = np.zeros((h // factor, w // factor), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            plane = raw[dy::2, dx::2]
            small = cv2.resize(plane, (plane.shape[1] // factor, plane.shape[0] // factor),
                               interpolation=cv2.INTER_AREA)
            out[dy::2, dx::2] = small
    return out


def make_iss(factor: int, keep_nef: bool) -> None:
    import rawpy

    print("downloading", NEF_URL)
    data = urllib.request.urlopen(NEF_URL, timeout=120).read()
    if keep_nef:
        (ROOT / "data").mkdir(exist_ok=True)
        (ROOT / "data" / "iss030e122639.NEF").write_bytes(data)

    with rawpy.imread(io.BytesIO(data)) as r:
        raw = r.raw_image_visible.copy()
        desc = r.color_desc.decode()
        pattern = "".join(desc[i] for i in r.raw_pattern.flatten())  # -> e.g. "RGGB"
        black = float(np.mean(r.black_level_per_channel))
        white = float(r.white_level)
        cam_wb = np.array(r.camera_whitebalance[:3], float)
        cam_wb = cam_wb / cam_wb[1]
        ccm = ccm_from_xyz2cam(r.rgb_xyz_matrix[:3])
        thumb = r.extract_thumb()

    small = bayer_downscale(raw, factor)
    # keep raw-like integer values; 16-bit PNG is lossless
    cv2.imwrite(str(SAMPLES / "iss_aurora_bayer.png"), np.round(small).astype(np.uint16))

    jpg = Image.open(io.BytesIO(thumb.data)).convert("RGB")
    jpg = jpg.resize((small.shape[1], small.shape[0]), Image.LANCZOS)
    jpg.save(SAMPLES / "iss_aurora_camera.jpg", quality=92)

    meta = {
        "name": "ISS aurora (real Nikon D3S RAW)",
        "pattern": pattern,
        "black_level": black,
        "white_level": white,
        "camera_wb": cam_wb.round(4).tolist(),
        "ccm": np.asarray(ccm, float).round(4).tolist(),
        "downscale_factor": factor,
        "source": "NASA ISS030-E-122639 via rawpy test data (" + NEF_URL + ")",
        "license": "Public domain (NASA)",
    }
    (SAMPLES / "iss_aurora.json").write_text(json.dumps(meta, indent=2))
    print("wrote ISS sample", small.shape, meta["pattern"])


def make_photos() -> None:
    from skimage import data

    for name in ("coffee", "chelsea", "astronaut", "rocket"):
        img = getattr(data, name)()
        Image.fromarray(img).save(SAMPLES / f"{name}.jpg", quality=95)
        print("wrote", name, img.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=5, help="Bayer downscale factor for the NEF")
    ap.add_argument("--keep-nef", action="store_true", help="save the full NEF to data/")
    args = ap.parse_args()
    SAMPLES.mkdir(exist_ok=True)
    make_photos()
    make_iss(args.factor, args.keep_nef)
