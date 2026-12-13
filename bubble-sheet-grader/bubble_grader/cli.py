"""Command line interface.

    python -m bubble_grader template  --out templates/answer_sheet.pdf
    python -m bubble_grader synth     --out data/synthetic --n 20
    python -m bubble_grader grade     --key answer_key.csv  data/synthetic/images --out outputs/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .grading import load_key, write_results
from .layout import SheetLayout
from .pipeline import grade_image
from .reader import Thresholds

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _layout(args) -> SheetLayout:
    return SheetLayout.from_json(args.layout) if args.layout else SheetLayout()


def cmd_template(args) -> int:
    from .template import save_template

    layout = _layout(args)
    for p in save_template(layout, args.out, dpi=args.dpi, title=args.title):
        print("wrote", p)
    layout.to_json(Path(args.out).with_suffix(".layout.json"))
    return 0


def cmd_synth(args) -> int:
    from .synth import generate_dataset

    out = generate_dataset(args.out, n=args.n, n_questions=args.questions, seed=args.seed,
                           layout=_layout(args), hard_fraction=args.hard)
    print(f"wrote {args.n} synthetic photos + ground truth to {out}")
    return 0


def cmd_grade(args) -> int:
    layout = _layout(args)
    key = load_key(args.key)
    if len(key) > layout.num_questions:
        print(f"key has {len(key)} questions but the sheet only has {layout.num_questions}", file=sys.stderr)
        return 2
    files = []
    for src in args.inputs:
        p = Path(src)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT) if p.is_dir() else [p]
    if not files:
        print("no images found", file=sys.stderr)
        return 2
    th = Thresholds(filled_rel=args.filled_rel, blank_rel=args.blank_rel)
    out = Path(args.out)
    ann = None if args.no_annotate else out / "annotated"
    results = []
    for f in files:
        res, _ = grade_image(f, key, layout, th, ann)
        results.append(res)
        tag = f"{res.score}/{len(key)}" if res.status != "failed" else res.error
        print(f"{f.name:30s} id={res.student_id or '-':10s} {tag:12s} {res.status}"
              + (f"  [{'; '.join(res.flags)}]" if res.flags else ""))
    summary = write_results(results, key, layout.choice_letters, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{summary['sheets']} sheets, {summary['review']} need manual review "
          f"({summary['failed']} could not be read). Results in {out}/")
    return 0


def cmd_inspect(args) -> int:
    import cv2

    from .inspect_sheet import draw, inspect

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for src in args.inputs:
        img = cv2.imread(src)
        if img is None:
            print(f"{src}: could not read")
            continue
        ins = inspect(img)
        print(f"{Path(src).name:40s} bubbles={len(ins.centers):4d} {ins.counts}")
        cv2.imwrite(str(out / f"{Path(src).stem}_inspected.jpg"), draw(ins))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bubble_grader", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", help="layout JSON (default: built-in 60-question A-E sheet)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template", help="render the printable answer sheet")
    t.add_argument("--out", default="templates/answer_sheet.pdf")
    t.add_argument("--dpi", type=float, default=300)
    t.add_argument("--title", default=None)
    t.set_defaults(func=cmd_template)

    s = sub.add_parser("synth", help="generate synthetic filled + photographed sheets")
    s.add_argument("--out", default="data/synthetic")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--questions", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hard", type=float, default=0.3, help="fraction of harsh photos")
    s.set_defaults(func=cmd_synth)

    g = sub.add_parser("grade", help="grade photographed sheets")
    g.add_argument("inputs", nargs="+", help="image files or folders")
    g.add_argument("--key", required=True, help="answer key CSV (question,answer)")
    g.add_argument("--out", default="outputs")
    g.add_argument("--filled-rel", type=float, default=Thresholds.filled_rel)
    g.add_argument("--blank-rel", type=float, default=Thresholds.blank_rel)
    g.add_argument("--no-annotate", action="store_true")
    g.set_defaults(func=cmd_grade)

    i = sub.add_parser("inspect", help="template-free bubble check on ANY bubble-sheet image")
    i.add_argument("inputs", nargs="+")
    i.add_argument("--out", default="outputs/inspect")
    i.set_defaults(func=cmd_inspect)

    args = ap.parse_args(argv)
    return args.func(args)
