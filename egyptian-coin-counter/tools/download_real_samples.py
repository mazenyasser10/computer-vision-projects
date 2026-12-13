"""Download openly licensed photos of real Egyptian coins from Wikimedia Commons.

The list of files, their licences, authors and the coins they show is in
`samples/real_manifest.json`. Images go to `data/real_web/` (git-ignored) with
an ATTRIBUTION.md next to them. Nothing is committed; re-run this to rebuild.

    python tools/download_real_samples.py
    python tools/download_real_samples.py --out data/real_web --delay 5

Wikimedia rate-limits aggressive clients, so the script identifies itself,
asks for images at most 1280 px wide (a standard thumbnail size) and backs off
on HTTP 429.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "egyptian-coin-counter/1.0 (CSE381 coursework; https://github.com/mazenyasser10/computer-vision-projects)"
ROOT = Path(__file__).resolve().parents[1]


def _get(url: str, retries: int = 6, delay: float = 10.0) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError:
            pass
        wait = delay * (2 ** attempt)
        print(f"  busy, retrying in {wait:.0f}s")
        time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def resolve(titles: list[str], width: int = 1280) -> dict[str, str]:
    """Map each File: title to a download URL (original, or a 1280px thumbnail)."""
    params = {
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|size", "iiurlwidth": width, "titles": "|".join(titles),
    }
    data = json.loads(_get(API + "?" + urllib.parse.urlencode(params)))
    normalized = {n["to"]: n["from"] for n in data["query"].get("normalized", [])}
    urls = {}
    for page in data["query"]["pages"].values():
        info = page["imageinfo"][0]
        url = info["thumburl"] if info["width"] > width else info["url"]
        urls[normalized.get(page["title"], page["title"])] = url.split("?")[0]
    return urls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "samples" / "real_manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "real_web"))
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between downloads")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    urls = resolve([item["title"] for item in manifest])

    lines = ["# Attribution", "", "Images downloaded from Wikimedia Commons by tools/download_real_samples.py.", ""]
    for item in manifest:
        dest = out / item["file"]
        if not dest.exists():
            print(f"downloading {item['title']}")
            dest.write_bytes(_get(urls[item["title"]]))
            time.sleep(args.delay)
        lines.append(f"- `{item['file']}`: [{item['title']}]({item['page']}) by {item['author']}, {item['license']}"
                     + (" (resized)" if item.get("resized") else ""))
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(manifest)} images in {out}")


if __name__ == "__main__":
    main()
