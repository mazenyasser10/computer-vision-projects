"""A crop manifest is a CSV next to the crops with one row per face crop.

Columns
-------
path    crop file, relative to the manifest's folder
label   0 = real, 1 = fake
group   the video (or source image) the crop came from; video-level voting groups on it
source  'real' or the manipulation method (Deepfakes, FaceSwap, ...)
split   train / val / test
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

FIELDS = ["path", "label", "group", "source", "split"]


@dataclass
class Row:
    path: str
    label: int
    group: str
    source: str
    split: str


def write_manifest(rows: list[Row], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def read_manifest(path: str | Path, split: str | None = None) -> list[Row]:
    with Path(path).open(newline="") as f:
        rows = [Row(r["path"], int(r["label"]), r["group"], r["source"], r["split"])
                for r in csv.DictReader(f)]
    if split is not None:
        rows = [r for r in rows if r.split == split]
    return rows
