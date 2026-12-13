"""Semi-real benchmark: real ID-card specimen artwork, synthetic camera pose + harsh light.

    python scripts/download_samples.py                      # fetch specimens first
    python scripts/make_semireal.py --per-card 5            # -> data/semireal/*.jpg + .json
    python scripts/evaluate.py data/semireal

There is no hand-typed ground truth for the specimens, so the reference is the set of words
Tesseract reads with high confidence (>= 80) on the clean, flat specimen scan, and the score is
*word recall*: the fraction of those words OCR still finds in the harsh-light photo. That
isolates what rectification + ISP recover, without counting the guilloche noise Tesseract
hallucinates even on a perfect scan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rectifier.ocr import confident_words, tesseract_available  # noqa: E402
from rectifier.synth import make_sample  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/real/id_specimen")
    ap.add_argument("--out", default="data/semireal")
    ap.add_argument("--per-card", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=0.8)
    a = ap.parse_args()
    if not tesseract_available():
        sys.exit("Tesseract is needed to build the reference text (see README)")
    files = sorted(f for f in os.listdir(a.cards) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if not files:
        sys.exit(f"no card images in {a.cards}; run scripts/download_samples.py first")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n = 0
    for f in files:
        card = cv2.imread(os.path.join(a.cards, f), cv2.IMREAD_COLOR)
        if card is None:
            continue
        if card.shape[0] > card.shape[1]:
            print(f"skip {f}: portrait card")
            continue
        words = confident_words(card)
        if len(words) < 5:
            print(f"skip {f}: clean scan has too few confidently-read words to score against")
            continue
        print(f"{f}: {len(words)} reference words: {' '.join(words)}")
        for k in range(a.per_card):
            s = make_sample(rng, card=card, text=" ".join(words), kind="id-specimen", strength=a.strength)
            stem = os.path.join(a.out, f"{os.path.splitext(f)[0]}_{k:02d}")
            cv2.imwrite(stem + ".jpg", s.image)
            json.dump({"corners": s.corners.tolist(), "words": words, "kind": s.kind, "source": f,
                       "words_are": "words Tesseract reads with conf>=80 on the clean specimen scan"},
                      open(stem + ".json", "w"), indent=1)
            n += 1
    print(f"wrote {n} semi-real samples to {a.out}/")
