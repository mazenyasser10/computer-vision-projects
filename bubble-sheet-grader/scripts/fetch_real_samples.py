"""Download real, openly licensed bubble-sheet photos/scans for testing.

Images come from the OMRChecker repository (MIT) at a pinned commit and are
saved under data/real_samples/ (git-ignored). Nothing is committed.

    python scripts/fetch_real_samples.py
"""

import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "real_samples"


def main() -> int:
    manifest = json.loads((HERE / "real_samples.json").read_text())
    repo = manifest["source"].rstrip("/").split("github.com/")[1]
    base = f"https://raw.githubusercontent.com/{repo}/{manifest['commit']}/"
    OUT.mkdir(parents=True, exist_ok=True)
    for item in manifest["images"]:
        dst = OUT / item["path"].replace("samples/", "").replace("/", "__")
        if dst.exists():
            continue
        print("fetching", item["path"])
        urllib.request.urlretrieve(base + item["path"], dst)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest['images'])} images in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
