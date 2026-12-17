"""How useful is the report's "the model is not sure" warning on real photos?

Runs the farmer-report model on the 69 PlantDoc test photos and compares
accuracy when the report is confident (top-1 >= 50 %) with accuracy when it
warns. Also records the severity grade per photo. Writes
results/report_plantdoc.json.

    python scripts/report_eval.py        # needs data/plantdoc and models/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from farmer_report import default_model  # noqa: E402
from leafcls.classes import CLASSES  # noqa: E402
from leafcls.data import list_images, read_bgr  # noqa: E402
from leafcls.report import CONFIDENT, build  # noqa: E402
from leafcls.severity import measure  # noqa: E402
from predict import Diagnoser  # noqa: E402


def main():
    model = default_model()
    d = Diagnoser(cnn_path=model)
    paths, labels = list_images(ROOT / "data" / "plantdoc")
    rows = []
    for p, y in zip(paths, labels):
        r = build(p.name, d.cnn_probs(p), measure(read_bgr(p)))
        rows.append({"file": f"{CLASSES[y]}/{p.name}", "true": CLASSES[y], "pred": r.label,
                     "confidence": round(r.confidence, 3), "confident": r.confident,
                     "severity_pct": r.severity_pct, "grade": r.grade})

    def acc(sel):
        return sum(x["true"] == x["pred"] for x in sel) / max(len(sel), 1)

    conf = [x for x in rows if x["confident"]]
    unsure = [x for x in rows if not x["confident"]]
    wrong = [x for x in rows if x["true"] != x["pred"]]
    out = {
        "model": str(model.relative_to(ROOT)),
        "threshold": CONFIDENT,
        "n": len(rows),
        "accuracy_all": acc(rows),
        "n_confident": len(conf), "accuracy_confident": acc(conf),
        "n_unsure": len(unsure), "accuracy_unsure": acc(unsure),
        "share_of_errors_flagged_unsure": sum(not x["confident"] for x in wrong) / max(len(wrong), 1),
        "photos": rows,
    }
    (ROOT / "results" / "report_plantdoc.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "photos"}, indent=2))


if __name__ == "__main__":
    main()
