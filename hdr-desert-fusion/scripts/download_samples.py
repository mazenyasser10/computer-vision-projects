#!/usr/bin/env python3
"""Download real, openly published exposure brackets into data/ (git-ignored).

Usage:
  python scripts/download_samples.py               # every set
  python scripts/download_samples.py memorial      # one set
  python scripts/download_samples.py --list

Each set lands in data/<name>/ with an exposures.csv the pipeline reads, plus a
SOURCE.txt with the author, license and original URLs. Nothing downloaded here
is committed; see the README for attribution.

Wikimedia's servers rate-limit busy shared IPs (HTTP 429). The script backs off
and retries; if it still fails, run it again later from another connection.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "cse381-hdr-coursework-sample-fetcher/0.1 (educational; low volume)"
ROOT = Path(__file__).resolve().parents[1] / "data"

OPENCV = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/hdr/exposures/"
WIKI = "https://upload.wikimedia.org/wikipedia/commons/"

# frames: (file name to save, URL, exposure time in seconds)
SETS = {
    "memorial": {
        "title": "Stanford Memorial Church interior (bright stained glass, dark nave)",
        "author": "Paul Debevec (Debevec & Malik, SIGGRAPH 1997), redistributed in OpenCV's opencv_extra test data",
        "license": "Research/educational use as published by the author; not an open content license. Do not redistribute.",
        "page": "https://www.pauldebevec.com/Research/HDR/",
        # list.txt in opencv_extra stores 1/t; memorial00 is the longest exposure (32 s).
        # We take every second frame: 8 exposures, 2 EV apart.
        "frames": [(f"memorial{i:02d}.png", f"{OPENCV}memorial{i:02d}.png", 2.0 ** (5 - i)) for i in range(0, 16, 2)],
    },
    "horse-stable": {
        "title": "Horse stable, 3 handheld frames 1 EV apart",
        "author": "Nevit Dilmen, Wikimedia Commons",
        "license": "CC BY-SA 3.0",
        "page": "https://commons.wikimedia.org/wiki/File:Stable_P1000984.JPG",
        "frames": [
            ("Stable_P1000985.JPG", WIKI + "3/32/Stable_P1000985.JPG", 1 / 160),
            ("Stable_P1000984.JPG", WIKI + "4/40/Stable_P1000984.JPG", 1 / 80),
            ("Stable_P1000986.JPG", WIKI + "3/31/Stable_P1000986.JPG", 1 / 40),
        ],
    },
}


def fetch(url: str, dest: Path, tries: int = 5) -> None:
    for k in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if data[:15].lower().startswith(b"<!doctype html"):
                raise urllib.error.HTTPError(url, 429, "HTML error page", {}, None)
            dest.write_bytes(data)
            return
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            wait = 20 * (k + 1)
            print(f"  rate-limited, retrying in {wait}s")
            time.sleep(wait)


def download(name: str) -> bool:
    spec = SETS[name]
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] {spec['title']}")
    rows = []
    try:
        for fname, url, t in spec["frames"]:
            dest = out / fname
            if not dest.exists():
                print("  ", fname)
                fetch(url, dest)
                time.sleep(1)
            rows.append((fname, t))
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {e}")
        return False
    if all(t is not None for _, t in rows):
        with (out / "exposures.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["filename", "exposure_time"])
            w.writerows((f, repr(t)) for f, t in rows)
    (out / "SOURCE.txt").write_text(
        f"{spec['title']}\nAuthor: {spec['author']}\nLicense: {spec['license']}\nPage: {spec['page']}\n"
        + "".join(f"{u}\n" for _, u, _ in spec["frames"])
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", help=f"any of: {', '.join(SETS)}")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, v in SETS.items():
            print(f"{k:14s} {v['license']:12.12s}  {v['title']}")
        return
    ok = all([download(n) for n in (args.sets or SETS)])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
