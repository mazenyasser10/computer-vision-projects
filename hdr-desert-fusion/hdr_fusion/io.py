"""Loading exposure brackets and their exposure times."""
from __future__ import annotations

import csv
import re
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# EXIF tag 33434 = ExposureTime (seconds), stored in the Exif sub-IFD (0x8769).
_EXIF_IFD = 0x8769
_EXPOSURE_TIME = 33434


def _exif_exposure(path: Path) -> float | None:
    try:
        from PIL import Image
    except ImportError:  # Pillow is optional
        return None
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(_EXIF_IFD).get(_EXPOSURE_TIME) or exif.get(_EXPOSURE_TIME)
    except Exception:
        return None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _filename_exposure(path: Path) -> float | None:
    """Parse names like `scene_1-250.jpg`, `scene_0.004s.png` or `ev_1_8.jpg`."""
    stem = path.stem
    m = re.search(r"(\d+)[-_/](\d+)(?:s)?$", stem)
    if m:
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    m = re.search(r"(\d+(?:\.\d+)?)s$", stem)
    if m:
        return float(m.group(1))
    return None


def _csv_exposures(folder: Path) -> dict[str, float]:
    """Read `exposures.csv` with columns `filename,exposure_time`."""
    table = folder / "exposures.csv"
    if not table.exists():
        return {}
    out: dict[str, float] = {}
    with table.open(newline="") as fh:
        for row in csv.DictReader(fh):
            out[row["filename"].strip()] = float(Fraction(row["exposure_time"].strip()))
    return out


def load_bracket(folder: str | Path) -> tuple[list[np.ndarray], np.ndarray, list[Path]]:
    """Load every image in `folder` as 8-bit BGR plus exposure times in seconds.

    Exposure times come, in priority order, from `exposures.csv`, EXIF, then the
    filename. Images are returned sorted from darkest (shortest) to brightest.
    """
    folder = Path(folder)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(paths) < 2:
        raise ValueError(f"need at least 2 exposures in {folder}, found {len(paths)}")
    table = _csv_exposures(folder)
    images, times = [], []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not read {p}")
        t = table.get(p.name) or _exif_exposure(p) or _filename_exposure(p)
        if t is None:
            raise ValueError(
                f"no exposure time for {p.name}: add exposures.csv, keep EXIF, "
                "or name files like scene_1-250.jpg"
            )
        images.append(img)
        times.append(t)
    shapes = {im.shape for im in images}
    if len(shapes) != 1:
        raise ValueError(f"bracket images differ in size: {shapes}")
    order = np.argsort(times)
    return (
        [images[i] for i in order],
        np.asarray(times, dtype=np.float64)[order],
        [paths[i] for i in order],
    )


def save_bracket(folder: str | Path, images: list[np.ndarray], times: np.ndarray) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "exposures.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "exposure_time"])
        for i, (img, t) in enumerate(zip(images, times)):
            name = f"exp_{i}.png"
            cv2.imwrite(str(folder / name), img)
            w.writerow([name, repr(float(t))])
