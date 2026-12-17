"""Download real, openly licensed produce-next-to-a-ruler photos from
Wikimedia Commons into data/real/commons/ (git-ignored).

All files are by Frank C. Mueller, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0). If you publish results made
from them, credit "Frank C. Mueller / Wikimedia Commons, CC BY-SA 4.0" and
share derived images under the same licence.

Needs ordinary internet access (Wikimedia rate-limits shared cloud machines):
    python scripts/download_commons_samples.py [--width 1600]

The photos are taken at an angle, not straight down, and have a cm ruler,
not an ArUco marker, so use the scale-only ruler reference, e.g.
    python -m produce_sizer measure data/real/commons/Tomatensorte_Roma_02_(fcm).jpg \
        --scale-line X0,Y0,X17,Y17,170 --split --min-item-mm 40 --profile tomato
where (X0,Y0) and (X17,Y17) are the pixel positions of the 0 and 17 cm
ticks (read them off in any image viewer). Expect errors of 5-15 % from the
tilt; these are for testing segmentation and grading, not accuracy.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

FILES = [
    "Tomatensorte Roma 02 (fcm).jpg",       # 3 Roma tomatoes on a plate + ruler
    "Tomatensorte Ochsenherz 01 (fcm).jpg",  # 2 beefsteak tomatoes + ruler
    "Tomatensorte Campari 01 (fcm).jpg",     # 2 Campari tomatoes + ruler
    "Tomatensorte Gourmato 02 (fcm).jpg",    # 3 tomatoes + ruler
    "Tomatensorte Gourmato 03 (fcm).jpg",    # 3 tomatoes + ruler
]
API = "https://commons.wikimedia.org/w/api.php"
UA = "produce-sizer-coursework/0.1 (educational script)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1600, help="thumbnail width (0 = full resolution)")
    ap.add_argument("-o", "--out", default="data/real/commons")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    q = {
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|extmetadata", "titles": "|".join("File:" + f for f in FILES),
    }
    if a.width:
        q["iiurlwidth"] = str(a.width)
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers={"User-Agent": UA})
    pages = json.load(urllib.request.urlopen(req))["query"]["pages"].values()

    credits = []
    for p in pages:
        ii = p["imageinfo"][0]
        url = ii.get("thumburl") if a.width else ii["url"]
        name = p["title"].removeprefix("File:").replace(" ", "_")
        dst = out / name
        if not dst.exists():
            r = urllib.request.Request(url, headers={"User-Agent": UA})
            dst.write_bytes(urllib.request.urlopen(r).read())
        md = ii.get("extmetadata", {})
        credits.append({
            "file": name, "source": ii["descriptionurl"],
            "license": md.get("LicenseShortName", {}).get("value", "?"),
            "author": md.get("Attribution", {}).get("value", "Frank C. Mueller"),
        })
        print(f"{name}  ({credits[-1]['license']})")
    (out / "CREDITS.json").write_text(json.dumps(credits, indent=2))
    print(f"Saved {len(credits)} images and CREDITS.json to {out}")


if __name__ == "__main__":
    main()
