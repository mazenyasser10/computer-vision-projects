#!/usr/bin/env python3
"""Download real phone-captured document photos with ground-truth corners:
the SmartDoc 2015 Challenge 1 dataset (ICDAR 2015), CC BY 4.0.

150 hand-held video clips (30 printed A4 documents x 5 backgrounds, Google
Nexus 7, 1920x1080) with the 4 page corners annotated in every frame. The
archive is ~1 GB; this script streams it and keeps only every Nth frame, so
the extracted subset is small. Output matches evaluate.py's format:

  data/smartdoc/images/bg01_datasheet001_f0031.jpg
  data/smartdoc/labels.json      {"<name>": {"kind": "background01", "corners": [[x,y] TL,TR,BR,BL]}}
  data/smartdoc/LICENCE

  python data_tools/get_smartdoc.py                  # every 30th frame (~830 images)
  python data_tools/get_smartdoc.py --every 100      # ~250 images, quicker
  python data_tools/get_smartdoc.py --tar frames.tar.gz   # use an already downloaded archive

Source: https://github.com/jchazalon/smartdoc15-ch1-dataset (release v2.0.0)
Cite: Burie et al., "ICDAR2015 Competition on Smartphone Document Capture and
OCR (SmartDoc)", ICDAR 2015.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import tarfile
import urllib.request
from pathlib import Path

URL = "https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0/frames.tar.gz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/smartdoc")
    ap.add_argument("--every", type=int, default=30, help="keep every Nth frame of each clip")
    ap.add_argument("--tar", default=None, help="local frames.tar.gz instead of downloading")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    src = open(a.tar, "rb") if a.tar else urllib.request.urlopen(URL)
    print(f"streaming {a.tar or URL} (~1 GB) ...")

    wanted: dict[str, dict] = {}
    pending: dict[str, bytes] = {}  # frames seen before metadata.csv.gz in the stream
    labels = {}

    def name_for(path):
        bg, model, frame = path.split("/")
        return f"bg{bg[-2:]}_{model}_f{frame.split('_')[1].split('.')[0]}.jpg"

    def save(path, data):
        row = wanted[path]
        n = name_for(path)
        (out / "images" / n).write_bytes(data)
        c = lambda k: [float(row[k + "_x"]), float(row[k + "_y"])]  # noqa: E731
        labels[n] = {"kind": row["bg_name"], "model": row["model_name"],
                     "corners": [c("tl"), c("tr"), c("br"), c("bl")]}

    with tarfile.open(fileobj=src, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            if m.name == "metadata.csv.gz":
                rows = csv.DictReader(io.TextIOWrapper(gzip.open(tf.extractfile(m)), "utf-8"))
                for r in rows:
                    if (int(r["frame_index"]) - 1) % a.every == 0:
                        wanted[r["image_path"]] = r
                for p, d in list(pending.items()):
                    if p in wanted:
                        save(p, d)
                pending.clear()
            elif m.name == "LICENCE":
                (out / "LICENCE").write_bytes(tf.extractfile(m).read())
            elif m.name.endswith(".jpeg"):
                idx = int(m.name.rsplit("_", 1)[1].split(".")[0])
                if (idx - 1) % a.every:
                    continue
                data = tf.extractfile(m).read()
                if wanted:
                    if m.name in wanted:
                        save(m.name, data)
                else:
                    pending[m.name] = data
                if len(labels) % 100 == 0 and labels:
                    print(f"  {len(labels)} frames kept")
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"wrote {len(labels)} images + labels.json to {out}")


if __name__ == "__main__":
    main()
