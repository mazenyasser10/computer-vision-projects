"""Run the template-free bubble inspector on the downloaded real samples.

    python scripts/fetch_real_samples.py
    python scripts/eval_real_samples.py        # writes outputs/real_samples/
"""

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bubble_grader.inspect_sheet import draw, inspect  # noqa: E402

SRC = ROOT / "data" / "real_samples"
OUT = ROOT / "outputs" / "real_samples"


def main() -> int:
    if not (SRC / "manifest.json").exists():
        print("run scripts/fetch_real_samples.py first")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SRC / "manifest.json").read_text())
    print(f"{'image':55s} {'bubbles':>7s} {'filled':>6s} {'ambig':>5s} {'expected':>8s}")
    for item in manifest["images"]:
        name = item["path"].replace("samples/", "").replace("/", "__")
        img = cv2.imread(str(SRC / name))
        if img is None:
            print(f"{name:55s} missing")
            continue
        ins = inspect(img)
        c = ins.counts
        exp = item.get("expected_filled", "")
        mark = "" if exp == "" else ("  ok" if exp == c["filled"] else "  MISMATCH")
        print(f"{name:55s} {len(ins.centers):7d} {c['filled']:6d} {c['ambiguous']:5d} {str(exp):>8s}{mark}")
        cv2.imwrite(str(OUT / f"{Path(name).stem}_inspected.jpg"), draw(ins))
    print(f"\nannotated images in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
