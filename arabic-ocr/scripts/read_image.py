"""Run the full pipeline on an image: binarize -> segment -> classify -> text.

  python scripts/read_image.py samples/ba-ya.png --model runs/combined.pt
Writes <out>/<name>_annotated.png (boxes + predicted letter names, reading order),
<out>/<name>_mask.png (binarized ink) and <out>/<name>_crops.png (the 32x32 model inputs).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arabic_ocr import model as M  # noqa: E402
from arabic_ocr.labels import LETTERS, NAMES  # noqa: E402
from arabic_ocr.reader import Reader  # noqa: E402


def annotate(img, result):
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = max(1.0, 1000 / vis.shape[1])
    vis = cv2.resize(vis, None, fx=scale, fy=scale)
    n = 0
    for line in result["lines"]:
        for b, ch, conf in zip(line["boxes"], line["text"], line["conf"]):
            x0, y0, x1, y1 = (int(v * scale) for v in (b.x0, b.y0, b.x1, b.y1))
            col = (0, 160, 0) if conf > 0.8 else (0, 140, 255) if conf > 0.5 else (0, 0, 255)
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 1)
            cv2.putText(vis, NAMES[LETTERS.index(ch)], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
            cv2.putText(vis, str(n), (x0, y1 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 0, 120), 1)
            n += 1
    return vis


def crops_sheet(result, per_row=20):
    crops = [c for line in result["lines"] for c in line["crops"]]
    if not crops:
        return np.zeros((32, 32), np.uint8)
    pad = [np.pad(c, 2, constant_values=80) for c in crops]
    rows = [pad[i:i + per_row] for i in range(0, len(pad), per_row)]
    rows[-1] += [np.zeros_like(pad[0])] * (per_row - len(rows[-1]))
    return cv2.resize(np.vstack([np.hstack(r) for r in rows]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lexicon", help="optional word list for nearest-word correction")
    ap.add_argument("--no-rules", action="store_true", help="skip ruled-line removal")
    ap.add_argument("--out", default="outputs/read")
    a = ap.parse_args()

    net, _ = M.load(a.model)
    lex = Path(a.lexicon).read_text(encoding="utf-8").split() if a.lexicon else None
    reader = Reader(net, lexicon=lex)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        img = cv2.imread(p)
        r = reader.read(img, rules=not a.no_rules)
        stem = Path(p).stem
        cv2.imwrite(str(out / f"{stem}_annotated.png"), annotate(img, r))
        cv2.imwrite(str(out / f"{stem}_mask.png"), r["mask"])
        cv2.imwrite(str(out / f"{stem}_crops.png"), crops_sheet(r))
        res = [{"text": l["text"], "corrected": l["corrected"],
                "mean_conf": float(np.mean(l["conf"])) if len(l["conf"]) else 0.0} for l in r["lines"]]
        print(stem)
        for i, l in enumerate(res):
            print(f"  line {i}: {l['text']}  (mean conf {l['mean_conf']:.2f})")
        (out / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
