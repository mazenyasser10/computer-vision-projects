"""Reader for the public PKLot dataset (Almeida et al., 2015).

PKLot ships one ``.xml`` next to each ``.jpg``. Each ``<space>`` has an ``id``, an ``occupied``
attribute ("0"/"1", sometimes missing) and a ``<contour>`` of ``<point x= y=>`` vertices (plus a
``<rotatedRect>`` we don't need). Because the camera is fixed per lot and the files are named by
timestamp, a single lot/camera folder works as a "fixed-camera clip over time".

Written from the published format description and checked on the UFPR04 subset used here.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .bays import Bay


def read_pklot_xml(path: str | Path) -> tuple[list[Bay], dict[str, bool | None]]:
    root = ET.parse(path).getroot()
    bays, labels = [], {}
    for sp in root.iter("space"):
        sid = sp.get("id")
        pts = [(int(float(p.get("x"))), int(float(p.get("y")))) for p in sp.iter("point")]
        if sid is None or len(pts) < 3:
            continue
        bays.append(Bay(sid, np.asarray(pts, dtype=np.int32)))
        occ = sp.get("occupied")
        labels[sid] = None if occ is None else occ.strip() == "1"
    return bays, labels


def labelled_frames(folder: str | Path):
    """Yield (image_path, labels_dict) for every image in a PKLot folder that has an XML file."""
    for img in sorted(Path(folder).rglob("*.jpg")):
        xml = img.with_suffix(".xml")
        if xml.exists():
            yield img, read_pklot_xml(xml)[1]


def prepare_pklot_folder(folder: str | Path, out_dir: str | Path) -> dict:
    """Turn one PKLot lot/camera folder into this project's inputs.

    Writes ``bays.json`` (from the first labelled image) and ``ground_truth.csv`` whose frame
    numbers match the order :func:`parking_counter.sources.iter_frames` reads the folder in.
    Unlabelled spaces are written as -1.
    """
    import csv

    import cv2

    from .bays import save_bays
    from .sources import IMG_EXT, timestamp_from_name

    folder, out = Path(folder), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXT)
    stamps = [timestamp_from_name(f.name) for f in files]
    if all(stamps):
        files = [f for _, f in sorted(zip(stamps, files))]
    bays = None
    rows = []
    for i, img in enumerate(files):
        xml = img.with_suffix(".xml")
        if not xml.exists():
            continue
        b, labels = read_pklot_xml(xml)
        if bays is None:
            bays = b
            im = cv2.imread(str(img))
            size = (im.shape[1], im.shape[0]) if im is not None else None
        ts = timestamp_from_name(img.name)
        rows.append([i, ts.isoformat() if ts else ""] + [
            -1 if labels.get(bay.id) is None else int(labels[bay.id]) for bay in bays
        ])
    if bays is None:
        raise FileNotFoundError(f"No .jpg + .xml pairs under {folder}")
    save_bays(out / "bays.json", bays, size)
    with (out / "ground_truth.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "timestamp"] + [b.id for b in bays])
        w.writerows(rows)
    return {"images": len(files), "labelled": len(rows), "bays": len(bays)}
