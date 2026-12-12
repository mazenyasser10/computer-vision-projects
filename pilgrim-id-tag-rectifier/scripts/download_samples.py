"""Download the openly licensed real sample images listed in samples/commons_manifest.json.

    python scripts/download_samples.py                 # -> data/real/{tag_photo,id_specimen}/ + ATTRIBUTION.md

Images come from Wikimedia Commons. They are NOT committed to the repo (licences such as
CC BY-SA require attribution and the files are large); this script fetches them and writes
ATTRIBUTION.md with the author and licence of every file, read live from the Commons API.

Two kinds:
  tag_photo    real photos of luggage / bag tags taken by people with ordinary cameras.
               Used as-is: detection + rectification + ISP on real optics and real light.
  id_specimen  official *specimen* ID-card artwork (fictional holders, no real personal data).
               These are flat scans, so scripts/make_semireal.py pastes them into synthetic
               harsh-light scenes with known corners ("semi-real" benchmark).

Wikimedia rate-limits aggressively; the script waits between files and honours Retry-After.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "CSE381-pilgrim-id-tag-rectifier/0.1 (course project; https://github.com/mazenyasser10/computer-vision-projects)"
HERE = os.path.dirname(os.path.abspath(__file__))


def _get(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 30 * (i + 1)
            print(f"    HTTP {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def info(title: str) -> dict:
    q = urllib.parse.urlencode({"action": "query", "titles": title, "prop": "imageinfo",
                                "iiprop": "url|extmetadata", "format": "json"})
    page = next(iter(json.loads(_get(f"{API}?{q}"))["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    m = ii.get("extmetadata", {})
    return {"url": ii["url"], "page": ii["descriptionurl"],
            "license": _strip(m.get("LicenseShortName", {}).get("value")),
            "license_url": m.get("LicenseUrl", {}).get("value", ""),
            "author": _strip(m.get("Artist", {}).get("value"))[:200]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(HERE, "..", "samples", "commons_manifest.json"))
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--delay", type=float, default=5.0, help="seconds between files")
    a = ap.parse_args()

    entries = json.load(open(a.manifest, encoding="utf-8"))
    rows = []
    for e in entries:
        name = re.sub(r"[^\w.\-]+", "_", e["title"].split(":", 1)[1])
        path = os.path.join(a.out, e["kind"], name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"{e['title']}", flush=True)
        try:
            meta = info(e["title"])
            if not os.path.exists(path):
                with open(path, "wb") as fh:
                    fh.write(_get(meta["url"]))
                time.sleep(a.delay)
        except Exception as ex:  # keep going; report at the end
            print(f"    FAILED: {ex}", file=sys.stderr)
            continue
        rows.append((e["kind"], name, meta))

    with open(os.path.join(a.out, "ATTRIBUTION.md"), "w", encoding="utf-8") as fh:
        fh.write("# Sample image attribution\n\nDownloaded from Wikimedia Commons by scripts/download_samples.py.\n\n"
                 "| Kind | File | Author | Licence | Source |\n|---|---|---|---|---|\n")
        for kind, name, m in rows:
            lic = f"[{m['license']}]({m['license_url']})" if m["license_url"] else m["license"]
            fh.write(f"| {kind} | {name} | {m['author']} | {lic} | [Commons]({m['page']}) |\n")
    print(f"\n{len(rows)}/{len(entries)} files in {a.out}/, attribution in {a.out}/ATTRIBUTION.md")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
