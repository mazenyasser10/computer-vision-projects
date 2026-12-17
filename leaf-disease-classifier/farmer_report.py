"""Farmer report: diagnosis + severity + what to do, in English and Arabic.

    python farmer_report.py samples/*.jpg     # writes outputs/reports/<name>.html
    python farmer_report.py leaf.jpg --out my_reports

For each photo it prints a short summary and writes a self-contained HTML
page (images embedded) that opens on any phone. The diagnosis uses the CNN
trained with real field photos (models/cnn_mixed_head.pt) when it exists,
because farmers photograph leaves in the field; otherwise the
PlantVillage-only CNN (models/cnn_head.pt).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from leafcls.data import read_bgr
from leafcls.report import build, to_html
from leafcls.severity import measure
from predict import CNN_PATH, HERE, Diagnoser

MIXED_PATH = HERE / "models" / "cnn_mixed_head.pt"


def default_model() -> Path:
    return MIXED_PATH if MIXED_PATH.exists() else CNN_PATH


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="outputs/reports", help="folder for the HTML reports")
    ap.add_argument("--model", default=None, help="CNN head (.pt); default: see above")
    args = ap.parse_args()

    model = Path(args.model) if args.model else default_model()
    print(f"model: {model.relative_to(HERE) if model.is_relative_to(HERE) else model}\n")
    d = Diagnoser(cnn_path=model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        sev = measure(read_bgr(path))
        rep = build(Path(path).name, d.cnn_probs(path), sev)
        dest = out / (Path(path).stem + ".html")
        dest.write_text(to_html(rep, sev), encoding="utf-8")
        print(rep.summary())
        print(f"  -> {dest}\n")


if __name__ == "__main__":
    main()
