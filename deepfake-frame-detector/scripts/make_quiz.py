"""Build a "Spot the fake" quiz: a single HTML page where a person guesses real or fake for
each face, then sees the true label, the model's answer and the Grad-CAM map of where the model
found its evidence. Scores are kept for the player and for the model.

  python scripts/make_quiz.py --ckpt runs/of_b0/best.pt --manifest data/openforensics/manifest.csv \
      --split test --n 12 --hard 0.25 --out docs/spot_the_fake.html

The deck is balanced between real and fake faces. --hard sets the share of the deck taken from
the faces the model finds hardest (wrong answers first, then the least confident), so the model
does not simply win every round. The page is self-contained (images are embedded) and works
offline in any browser; keys R / F answer, Space or Enter goes to the next face.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfd.data import build_transforms  # noqa: E402
from dfd.explain import GradCAM, overlay  # noqa: E402
from dfd.manifest import Row, read_manifest  # noqa: E402
from dfd.model import gradcam_layer, load_checkpoint  # noqa: E402

TEMPLATE = Path(__file__).with_name("quiz_template.html")


def load_rgb(path: Path) -> Image.Image:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


@torch.no_grad()
def score_rows(model, tf, root: Path, rows: list[Row], batch: int = 64) -> np.ndarray:
    """Fake probability for every row (used to find the hard faces)."""
    probs = []
    for k in range(0, len(rows), batch):
        x = torch.stack([tf(load_rgb(root / r.path)) for r in rows[k:k + batch]])
        probs.append(torch.sigmoid(model(x)).squeeze(1).numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def pick_deck(labels: np.ndarray, probs: np.ndarray, n: int, hard: float, rng: random.Random) -> list[int]:
    """Indices of a balanced deck. Per class, round(n/2 * hard) come from the hardest faces
    (model wrong first, then closest to 0.5), the rest are random. Order is shuffled."""
    deck = []
    for label in (0, 1):
        idx = [i for i in range(len(labels)) if labels[i] == label]
        k = min(n // 2 + (n % 2 if label else 0), len(idx))
        n_hard = min(k, round(k * hard))
        # distance from the wrong side: negative = model is wrong
        margin = {i: (probs[i] - 0.5) * (1 if label else -1) for i in idx}
        hardest = sorted(idx, key=lambda i: margin[i])[:n_hard]
        rest = [i for i in idx if i not in set(hardest)]
        deck += hardest + rng.sample(rest, k - n_hard)
    rng.shuffle(deck)
    return deck


def jpeg_b64(bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def build_cards(model, cam: GradCAM, tf, root: Path, rows: list[Row], tile: int) -> list[dict]:
    cards = []
    for r in rows:
        bgr = cv2.imread(str(root / r.path))
        x = tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0)
        heat, p = cam(x)
        cards.append({
            "img": jpeg_b64(cv2.resize(bgr, (tile, tile), interpolation=cv2.INTER_AREA)),
            "cam": jpeg_b64(cv2.resize(overlay(bgr, heat), (tile, tile), interpolation=cv2.INTER_AREA)),
            "label": int(r.label),
            "p": round(p, 4),
            "source": r.source,
        })
    return cards


def render(cards: list[dict], title: str, credit: str, threshold: float = 0.5) -> str:
    data = json.dumps({"cards": cards, "threshold": threshold, "credit": credit})
    html = TEMPLATE.read_text(encoding="utf-8")
    return html.replace("__TITLE__", title).replace("/*__DATA__*/null", data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=12, help="faces in the deck (half real, half fake)")
    ap.add_argument("--hard", type=float, default=0.25, help="share of the deck taken from the hardest faces")
    ap.add_argument("--pool", type=int, default=0, help="score only a random subset of the split (0 = all)")
    ap.add_argument("--tile", type=int, default=256, help="displayed image size in pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="Spot the fake")
    ap.add_argument("--credit", default="Faces: OpenForensics (Le et al., ICCV 2021), CC BY 4.0.")
    ap.add_argument("--out", default="spot_the_fake.html")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    model, ck = load_checkpoint(args.ckpt, "cpu")
    tf = build_transforms(ck["size"], train=False)
    root = Path(args.manifest).parent
    rows = read_manifest(args.manifest, args.split)
    if args.pool and len(rows) > args.pool:
        rows = rng.sample(rows, args.pool)
    if not rows:
        sys.exit(f"no rows for split {args.split!r}")

    probs = score_rows(model, tf, root, rows)
    labels = np.array([r.label for r in rows])
    deck = [rows[i] for i in pick_deck(labels, probs, args.n, args.hard, rng)]

    cam = GradCAM(model, gradcam_layer(model, ck["backbone"]))
    cards = build_cards(model, cam, tf, root, deck, args.tile)
    cam.remove()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(cards, args.title, args.credit), encoding="utf-8")
    model_right = sum((c["p"] >= 0.5) == bool(c["label"]) for c in cards)
    print(f"wrote {out}: {len(cards)} faces ({sum(c['label'] for c in cards)} fake), "
          f"model gets {model_right}/{len(cards)}")


if __name__ == "__main__":
    main()
