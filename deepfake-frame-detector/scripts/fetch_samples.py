"""Download openly licensed real face photos from Wikimedia Commons and make
face-swapped "fake" versions of them, for demos and an out-of-domain sanity check.

  python scripts/fetch_samples.py --out data/samples --count 24

What it writes
  data/samples/originals/   the downloaded photos, untouched
  data/samples/real/        face crops of the originals              (label 0)
  data/samples/fake/        face crops after a classical face swap   (label 1)
  data/samples/SOURCES.csv  file, Commons page, author, license, for every photo
  data/samples/manifest.csv crops in the manifest format (split = 'test'), so
                            `python evaluate.py --manifest data/samples/manifest.csv` works

Only files whose Commons licence is public domain, CC0, CC BY or CC BY-SA are kept.
The swaps are derivative works: keep the attribution from SOURCES.csv if you publish
them, and share CC BY-SA derivatives under the same licence.

Nothing here is committed to git (data/ is ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfd.faces import FaceDetector, crop_face  # noqa: E402
from dfd.manifest import Row, write_manifest  # noqa: E402
from dfd.swap import swap_face  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks API clients for a descriptive User-Agent; add your contact via --contact.
UA = "cse381-deepfake-frame-detector/0.1 (educational sample fetcher; {})"
OK_LICENSES = re.compile(r"^(public domain|pd\b|pd-|cc0|cc by(-sa)? [0-9.]+)", re.I)
DEFAULT_QUERIES = [
    'official portrait photograph filetype:bitmap',
    'headshot photograph filetype:bitmap',
]


def _get(url: str, ua: str, tries: int = 6) -> bytes:
    """GET with backoff: Wikimedia answers 429 with a Retry-After header when busy."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt
            print(f"rate limited, waiting {wait}s")
            time.sleep(min(wait, 600))
    raise RuntimeError("unreachable")


def api(params: dict, ua: str) -> dict:
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": 2})
    return json.loads(_get(f"{API}?{q}", ua))


def search_files(query: str, limit: int, ua: str) -> list[dict]:
    """File pages matching ``query`` with URL (scaled to 800px) and licence metadata."""
    data = api({
        "action": "query", "generator": "search", "gsrsearch": query, "gsrnamespace": 6,
        "gsrlimit": min(limit, 50), "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime", "iiurlwidth": 800,
    }, ua)
    out = []
    for page in data.get("query", {}).get("pages", []):
        ii = (page.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if ii.get("mime") not in ("image/jpeg", "image/png") or not OK_LICENSES.match(lic.strip()):
            continue
        artist = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
        out.append({
            "title": page["title"], "url": ii.get("thumburl") or ii["url"], "original": ii["url"],
            "page": ii.get("descriptionurl", ""), "license": lic,
            "license_url": meta.get("LicenseUrl", {}).get("value", ""), "author": artist,
        })
    return out


def download(url: str, ua: str, max_side: int = 1024) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(_get(url, ua), np.uint8), cv2.IMREAD_COLOR)
    if img is not None and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--count", type=int, default=24, help="photos with exactly one usable face to keep")
    ap.add_argument("--query", action="append", help="Commons search query (repeatable)")
    ap.add_argument("--detector", default="yunet", choices=["yunet", "haar"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--contact", default="no contact given",
                    help="URL or e-mail for the User-Agent, as Wikimedia's API policy asks")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    ua = UA.format(args.contact)
    out = Path(args.out)
    for sub in ("originals", "real", "fake"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    det = FaceDetector(args.detector, min_size=80)

    candidates = []
    for q in args.query or DEFAULT_QUERIES:
        candidates += search_files(q, 50, ua)
    seen, kept = set(), []  # kept: (meta, image, box, stem)
    for c in candidates:
        if len(kept) >= args.count or c["title"] in seen:
            continue
        seen.add(c["title"])
        img = None
        for url in dict.fromkeys([c["url"], c.get("original", c["url"])]):  # thumbnail, then original
            try:
                img = download(url, ua)
                break
            except Exception as e:  # noqa: BLE001 - skip any broken file
                print(f"skip {url}: {e}")
        if img is None:
            continue
        boxes = det.detect(img)
        if len(boxes) != 1:  # one clear face keeps the swap and the label unambiguous
            continue
        stem = f"commons_{len(kept):03d}"
        cv2.imwrite(str(out / "originals" / f"{stem}.jpg"), img)
        kept.append((c, img, boxes[0], stem))
        print(f"kept {c['title']} ({c['license']})")
        time.sleep(0.5)  # be polite to the API

    if len(kept) < 2:
        sys.exit("found fewer than 2 usable photos; try other --query values")

    rows, rng = [], random.Random(args.seed)
    for i, (meta, img, box, stem) in enumerate(kept):
        p = Path("real") / f"{stem}.png"
        cv2.imwrite(str(out / p), crop_face(img, box, 0.3, args.size))
        rows.append(Row(str(p), 0, f"real/{stem}", "real", "test"))
        # paste another person's face onto this photo
        j = rng.choice([k for k in range(len(kept)) if k != i])
        _, src_img, src_box, src_stem = kept[j]
        try:
            fake = swap_face(src_img, src_box, img, box)
        except (ValueError, cv2.error) as e:
            print(f"swap failed for {stem}: {e}")
            continue
        p = Path("fake") / f"{stem}_from_{src_stem}.png"
        cv2.imwrite(str(out / p), crop_face(fake, box, 0.3, args.size))
        rows.append(Row(str(p), 1, f"fake/{stem}", "classical_swap", "test"))

    with (out / "SOURCES.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "commons_title", "page", "author", "license", "license_url"])
        for meta, _, _, stem in kept:
            w.writerow([f"originals/{stem}.jpg", meta["title"], meta["page"], meta["author"],
                        meta["license"], meta["license_url"]])
    write_manifest(rows, out / "manifest.csv")
    print(f"{len(kept)} photos, {sum(r.label for r in rows)} swaps -> {out}")


if __name__ == "__main__":
    main()
