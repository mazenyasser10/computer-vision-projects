#!/usr/bin/env python3
"""Download real parking-lot photos: a 61-image subset of PKLot (UFPR04 camera, Dec 2012).

Source and licence
  PKLot - de Almeida, Oliveira, Silva Jr., Britto Jr., Koerich, "PKLot - A robust dataset for
  parking lot classification", Expert Systems with Applications 42(11), 2015.
  doi:10.1016/j.eswa.2015.02.009. Released by UFPR under CC BY 4.0.

The official archive (web.inf.ufpr.br) is ~4.6 GB and is often slow, so this script fetches a
small subset from a public GitHub mirror whose maintainers checked every JPG byte-for-byte
(SHA-256) against the official archive and kept the original XML labels. The commit is pinned so
the files can't change under us; SHA-256 hashes of what we downloaded are kept in
``pklot_ufpr04_manifest.json`` next to this script and checked on every download.

The images are 1280x720, one fixed camera, sunny / cloudy / rainy days, 07:30-21:00, which makes
them a time-lapse "clip over time" for the pipeline. Nothing downloaded here is committed.

Files are split by day so thresholds are never fitted on the days they are tested on:

  <out>/dev/        8, 11, 12 Dec 2012  (24 photos)  -> `fit` thresholds here
  <out>/test/       14, 15, 16 Dec 2012 (36 photos)  -> evaluate here
  <out>/reference/  22 Dec 2012 09:40, lot empty     -> --empty-reference

Usage:  python scripts/download_pklot_ufpr04.py [--out data/pklot_ufpr04]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/Kaizenix/TubesFIveclock"
COMMIT = "a82939a4cbc43db40af8f7df22c78e2c3f9ce4a0"
MANIFEST = Path(__file__).with_name("pklot_ufpr04_manifest.json")

STEMS = [
    "2012-12-08_07_30_02",
    "2012-12-08_09_10_04",
    "2012-12-08_10_50_06",
    "2012-12-08_12_30_08",
    "2012-12-08_14_10_09",
    "2012-12-08_15_50_11",
    "2012-12-08_17_30_13",
    "2012-12-08_20_00_16",
    "2012-12-11_14_51_07",
    "2012-12-11_16_06_08",
    "2012-12-11_16_56_09",
    "2012-12-11_17_41_10",
    "2012-12-11_18_31_11",
    "2012-12-11_19_16_12",
    "2012-12-11_20_06_13",
    "2012-12-11_20_51_14",
    "2012-12-12_10_00_05",
    "2012-12-12_11_25_06",
    "2012-12-12_12_50_08",
    "2012-12-12_14_15_10",
    "2012-12-12_15_40_11",
    "2012-12-12_17_05_13",
    "2012-12-12_18_30_15",
    "2012-12-12_19_55_16",
    "2012-12-14_07_35_02",
    "2012-12-14_08_50_04",
    "2012-12-14_10_00_05",
    "2012-12-14_11_15_07",
    "2012-12-14_12_30_08",
    "2012-12-14_13_40_10",
    "2012-12-14_14_55_11",
    "2012-12-14_16_05_13",
    "2012-12-14_17_20_14",
    "2012-12-14_18_35_15",
    "2012-12-14_19_45_17",
    "2012-12-14_21_00_18",
    "2012-12-15_07_30_02",
    "2012-12-15_08_10_03",
    "2012-12-15_08_50_04",
    "2012-12-15_09_30_05",
    "2012-12-15_12_25_08",
    "2012-12-15_13_05_09",
    "2012-12-15_13_40_10",
    "2012-12-15_14_20_11",
    "2012-12-15_15_00_11",
    "2012-12-15_15_40_12",
    "2012-12-15_16_20_13",
    "2012-12-15_17_25_14",
    "2012-12-16_11_20_07",
    "2012-12-16_12_10_07",
    "2012-12-16_12_55_08",
    "2012-12-16_13_45_10",
    "2012-12-16_14_30_10",
    "2012-12-16_15_20_12",
    "2012-12-16_16_05_12",
    "2012-12-16_16_55_13",
    "2012-12-16_17_40_14",
    "2012-12-16_18_30_15",
    "2012-12-16_19_15_16",
    "2012-12-16_20_05_17",
    "2012-12-22_09_40_05",
]


def _get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            if k == tries - 1:
                raise RuntimeError(f"failed to download {url}: {e}") from e
            time.sleep(2 ** k)
    raise AssertionError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pklot_ufpr04")
    ap.add_argument("--write-manifest", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    known = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    hashes = {}
    for i, stem in enumerate(STEMS, 1):
        for sub, ext in (("images", ".jpg"), ("annotations", ".xml")):
            name = stem + ext
            split = "reference" if stem.startswith("2012-12-22") else (
                "dev" if stem[:10] in ("2012-12-08", "2012-12-11", "2012-12-12") else "test")
            (out / split).mkdir(exist_ok=True)
            dst = out / split / name
            if not dst.exists():
                dst.write_bytes(_get(f"{MIRROR}/{COMMIT}/data/{sub}/{name}"))
            h = hashlib.sha256(dst.read_bytes()).hexdigest()
            hashes[name] = h
            if not a.write_manifest and known.get(name) and known[name] != h:
                dst.unlink()
                print(f"checksum mismatch for {name}; file removed", file=sys.stderr)
                return 1
        print(f"\r{i}/{len(STEMS)}", end="", flush=True)
    print(f"\nPKLot UFPR04 subset ready in {out}  (CC BY 4.0, cite Almeida et al. 2015)")
    if a.write_manifest:
        MANIFEST.write_text(json.dumps(hashes, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
