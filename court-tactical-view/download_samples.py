#!/usr/bin/env python3
"""Download the openly licensed real court photos listed in samples/real_images.json.

Images come from Wikimedia Commons as 1280 px thumbnails and are saved to
data/real/ (git-ignored). Licences and authors are in the JSON file and the
README. Wikimedia rate-limits bursts, so the script waits and retries on 429.

  python download_samples.py
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = "court-tactical-view/1.0 (CSE381 coursework; python urllib)"


def fetch(url, tries=8):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = 15 * (i + 1)
            print(f"  rate-limited, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def main():
    here = Path(__file__).parent
    items = json.loads((here / "samples" / "real_images.json").read_text())
    out = here / "data" / "real"
    out.mkdir(parents=True, exist_ok=True)
    for it in items:
        dst = out / it["file"]
        if dst.exists():
            print(f"have {dst.name}")
            continue
        print(f"get  {dst.name}  ({it['license']}, {it['author']})")
        dst.write_bytes(fetch(it["download_url"]))
        time.sleep(3)
    print(f"done: {len(items)} images in {out}/")


if __name__ == "__main__":
    main()
