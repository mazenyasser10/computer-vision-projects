"""Word-level accuracy of the full pipeline on synthetic handwritten words.

No public dataset pairs AHCD-style isolated letters with word labels, so we build
words from *held-out AHCD test letters* (never seen in training): for each word in
the lexicon we pick a random test image per letter, paste the letters right-to-left
with random gaps, scale, baseline jitter, then render them as dark ink on a light,
unevenly lit, noisy "paper". The reader must then binarize, segment, order and
classify, exactly as on a real photo.

Caveat: real Arabic handwriting joins most letters; these words use isolated forms
(like text written letter by letter, e.g. children's worksheets or crosswords).

  python scripts/word_benchmark.py --model runs/combined.pt --n 1000
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arabic_ocr import data, model as M  # noqa: E402
from arabic_ocr.labels import LETTERS  # noqa: E402
from arabic_ocr.reader import Reader, edit_distance  # noqa: E402

WORDS = [w.strip() for w in (ROOT / "lexicon.txt").read_text(encoding="utf-8").split() if w.strip()]


def render_word(word, pools, rng):
    """pools[c] = array of 32x32 test images of letter index c (white on black)."""
    glyphs = []
    for ch in word:
        c = LETTERS.index(ch)
        im = pools[c][rng.integers(len(pools[c]))]
        s = rng.uniform(2.0, 3.5)  # upscale like a phone photo of handwriting
        glyphs.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
    h = max(g.shape[0] for g in glyphs) + 40
    gaps = [int(rng.integers(8, 25)) for _ in glyphs]
    w = sum(g.shape[1] for g in glyphs) + sum(gaps) + 40
    ink = np.zeros((h, w), np.uint8)
    x = w - 20
    for g, gap in zip(glyphs, gaps):  # right to left
        x -= g.shape[1]
        y = 20 + int(rng.integers(0, h - 40 - g.shape[0] + 1))
        ink[y:y + g.shape[0], x:x + g.shape[1]] = np.maximum(ink[y:y + g.shape[0], x:x + g.shape[1]], g)
        x -= gap
    # paper: light background with an illumination gradient, ink colour, sensor noise, blur
    yy, xx = np.mgrid[0:h, 0:w]
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    paper = rng.uniform(180, 235) + rng.uniform(0, 40) * (grad - grad.mean())
    ink_col = rng.uniform(10, 80)
    a = (ink / 255.0)
    img = paper * (1 - a) + ink_col * a + rng.normal(0, rng.uniform(2, 8), (h, w))
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-examples", type=int, default=6)
    ap.add_argument("--out", default="outputs/word_benchmark")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    _, _, xte, yte = data.load(["ahcd"], normalized=False)
    pools = {c: xte[yte == c] for c in range(28)}
    net, _ = M.load(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    words = [w for w in WORDS if all(ch in LETTERS[:28] for ch in w)]
    res = {"plain": [0, 0], "lexicon": [0, 0], "seg_ok": 0}
    char_err, char_tot, rows = 0, 0, []
    for k in range(a.n):
        word = words[rng.integers(len(words))]
        img = render_word(word, pools, rng)
        reader = Reader(net, lexicon=words, allowed=range(28))  # AHCD has no hamza class
        r = reader.read(img)
        pred = "".join(l["text"] for l in r["lines"])
        corr = reader.correct(pred) if pred else ""
        res["seg_ok"] += len(pred) == len(word)
        res["plain"][0] += pred == word
        res["lexicon"][0] += corr == word
        char_err += edit_distance(pred, word)
        char_tot += len(word)
        rows.append({"word": word, "pred": pred, "lexicon": corr})
        if k < a.save_examples:
            cv2.imwrite(str(out / f"example_{k}.png"), img)
    n = a.n
    summary = {
        "n_words": n, "lexicon_size": len(words),
        "word_acc": res["plain"][0] / n,
        "word_acc_with_lexicon": res["lexicon"][0] / n,
        "char_error_rate": char_err / char_tot,
        "segmentation_count_correct": res["seg_ok"] / n,
        "model": a.model,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
