"""Benchmark: corner accuracy + OCR character accuracy, with an ablation of every ISP stage.

Needs a folder of images, each with a <name>.json next to it holding
    {"text": "...ground-truth text, one field per line...", "corners": [[x,y] x4]  (optional)}
make_synthetic.py writes exactly this; for real photos you type the text in yourself.

    python scripts/evaluate.py data/synthetic            # -> outputs/eval/results.csv + summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rectifier import ISPConfig, binarize, enhance, find_quad, rectify  # noqa: E402
from rectifier.ocr import char_accuracy, run_ocr, tesseract_available, word_recall  # noqa: E402

# name -> ISP config applied to the rectified card (None = no ISP)
VARIANTS: dict[str, ISPConfig | None] = {
    "rectified": None,
    "+wb": ISPConfig(denoise=None, flatten=None, clahe=False),
    "+clahe (clip 2)": ISPConfig(denoise=None, wb="none", flatten=None, clahe=True, clahe_clip=2.0),
    "+wb+clahe (clip 2)": ISPConfig(denoise=None, flatten=None, clahe=True, clahe_clip=2.0),
    "+wb+shading": ISPConfig(denoise=None),
    "default (denoise+wb+shading)": ISPConfig(),
    "default + clahe 1.2": ISPConfig(clahe=True, clahe_clip=1.2),
    "default + clahe 2.0": ISPConfig(clahe=True, clahe_clip=2.0),
    "default, per-channel shading": ISPConfig(flatten="per_channel"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-o", "--out", default="outputs/eval")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()

    do_ocr = not a.no_ocr
    if do_ocr and not tesseract_available():
        print("Tesseract not found: only corner accuracy will be reported", file=sys.stderr)
        do_ocr = False

    items = sorted(f for f in os.listdir(a.folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    items = [f for f in items if os.path.exists(os.path.join(a.folder, os.path.splitext(f)[0] + ".json"))]
    if a.limit:
        items = items[: a.limit]
    if not items:
        print("no image+json pairs found", file=sys.stderr)
        return 1
    os.makedirs(a.out, exist_ok=True)

    rows = []
    t0 = time.time()
    for f in items:
        img = cv2.imread(os.path.join(a.folder, f))
        gt = json.load(open(os.path.join(a.folder, os.path.splitext(f)[0] + ".json")))
        row: dict = {"image": f}
        q = find_quad(img)
        row["detected"] = q is not None
        row["method"] = q.method if q else ""
        gt_c = np.array(gt["corners"], np.float32) if gt.get("corners") else None
        if q is not None and gt_c is not None:
            row["corner_err_px"] = float(np.linalg.norm(q.corners - gt_c, axis=1).mean())
            # Relative to the card diagonal, so numbers compare across image sizes.
            row["corner_err_rel"] = row["corner_err_px"] / float(np.linalg.norm(gt_c[2] - gt_c[0]))
        if do_ocr:
            if "words" in gt:   # semi-real specimens: word recall against confident clean-scan words
                def score(im, _w=gt["words"]):
                    return word_recall(run_ocr(im, psm=11), _w)
            else:               # synthetic / hand-labelled: character accuracy against the full text
                def score(im, _t=gt["text"]):
                    return char_accuracy(run_ocr(im), _t)
            row["ocr:raw photo"] = score(img)
            if q is not None:
                rect = rectify(img, q.corners, inset=4)
                for name, cfg in VARIANTS.items():
                    im = rect if cfg is None else enhance(rect, cfg).image
                    row[f"ocr:{name}"] = score(im)
                full = enhance(rect, ISPConfig()).image
                row["ocr:default + binarize"] = score(binarize(full))
            if gt_c is not None:  # upper bound: perfect corners
                rect = rectify(img, gt_c, inset=4)
                row["ocr:default, oracle corners"] = score(enhance(rect).image)
        rows.append(row)
        print(f"{f}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items() if k != "image"), flush=True)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    det = sum(r["detected"] for r in rows)
    errs = np.array([r["corner_err_rel"] for r in rows if "corner_err_rel" in r])
    lines = [f"# Evaluation on `{a.folder}` ({n} images, {time.time() - t0:.0f} s)", "",
             f"- Card found: {det}/{n}"]
    if len(errs):
        lines += [f"- Corner error (mean of 4 corners, % of card diagonal): median {100 * np.median(errs):.2f}%, "
                  f"mean {100 * errs.mean():.2f}%",
                  f"- Corners within 2% of the diagonal: {int((errs < 0.02).sum())}/{len(errs)}"]
    ocr_keys = [k for k in keys if k.startswith("ocr:")]
    if ocr_keys:
        metric = "word recall" if any("words" in json.load(open(os.path.join(a.folder, os.path.splitext(r["image"])[0] + ".json")))
                                        for r in rows) else "character accuracy"
        lines += ["", f"| Variant | Mean {metric} | Median |", "|---|---|---|"]
        for k in ocr_keys:
            v = np.array([r[k] for r in rows if k in r])
            lines.append(f"| {k[4:]} | {100 * v.mean():.1f}% | {100 * np.median(v):.1f}% |")
        if metric == "word recall":
            lines += ["", "Word recall = share of the reference words (read with confidence >= 80 on the clean "
                      "specimen scan) that OCR finds again, order-free."]
        else:
            lines += ["", "Character accuracy = 1 - CER (Levenshtein distance / ground-truth length) on "
                      "upper-cased, whitespace-collapsed text, floored at 0."]
        lines += ["Images where no card was found count only in 'raw photo' and 'oracle corners'."]
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "summary.md"), "w").write(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
