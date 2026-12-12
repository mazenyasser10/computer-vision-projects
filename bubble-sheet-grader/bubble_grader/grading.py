"""Answer keys, per-student scores and item analysis."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .reader import BLANK, MULTIPLE, SheetRead


def load_key(path: str | Path) -> list[str]:
    """CSV with columns `question,answer` (1-based). Answers like `B`;
    `BD` means either B or D is accepted; `*` gives everyone the mark."""
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["question"])] = row["answer"].strip().upper()
    n = max(rows)
    missing = [q for q in range(1, n + 1) if q not in rows]
    if missing:
        raise ValueError(f"answer key is missing questions {missing}")
    return [rows[q] for q in range(1, n + 1)]


def save_key(key: list[str], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])
        for i, a in enumerate(key, 1):
            w.writerow([i, a])


def is_correct(answer: str, key: str) -> bool:
    if key == "*":
        return True
    return answer not in (BLANK, MULTIPLE) and answer in key


@dataclass
class SheetResult:
    source: str
    student_id: str
    answers: list[str]
    correct: list[bool]
    flags: list[str]
    status: str = "ok"  # ok | review | failed
    error: str = ""

    @property
    def score(self) -> int:
        return int(sum(self.correct))


def score_sheet(source: str, read: SheetRead, key: list[str]) -> SheetResult:
    answers = [q.answer for q in read.questions[: len(key)]]
    correct = [is_correct(a, k) for a, k in zip(answers, key)]
    flags = [f for f in read.flags
             if not f.startswith("Q") or int(f[1:].split(":")[0]) <= len(key)]
    if read.bubble_detect_rate < 0.6:
        flags.append(f"low bubble registration ({read.bubble_detect_rate:.0%})")
    return SheetResult(source, read.student_id, answers, correct, flags,
                       status="review" if flags else "ok")


def item_analysis(results: list[SheetResult], key: list[str], letters: str) -> list[dict]:
    """Facility index p (share correct), upper-lower discrimination D using the
    top/bottom 27 % of total scores, and how often each option was picked."""
    graded = [r for r in results if r.status != "failed"]
    if not graded:
        return []
    C = np.array([r.correct for r in graded], dtype=float)
    totals = C.sum(axis=1)
    order = np.argsort(totals)
    k = max(1, int(round(0.27 * len(graded))))
    low, high = order[:k], order[-k:]
    rows = []
    for q, ans in enumerate(key):
        p = C[:, q].mean()
        D = C[high, q].mean() - C[low, q].mean()
        picks = [r.answers[q] for r in graded]
        row = {"question": q + 1, "key": ans, "facility": round(p, 3),
               "discrimination": round(D, 3),
               "blank": picks.count(BLANK), "multiple": picks.count(MULTIPLE)}
        for L in letters:
            row[L] = picks.count(L)
        notes = []
        if p < 0.3:
            notes.append("hard")
        elif p > 0.9:
            notes.append("easy")
        if len(graded) >= 5 and D < 0.2:
            notes.append("poor discrimination")
        wrong = {L: row[L] for L in letters if L not in ans}
        if wrong and max(wrong.values()) > row.get(ans[0], 0) and ans != "*":
            notes.append(f"distractor {max(wrong, key=wrong.get)} beats key: check key")
        row["notes"] = "; ".join(notes)
        rows.append(row)
    return rows


def write_results(results: list[SheetResult], key: list[str], letters: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(key)
    with open(out_dir / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "score", "out_of", "percent", "status", "flags"]
                   + [f"Q{i}" for i in range(1, n + 1)])
        for r in results:
            pct = round(100 * r.score / n, 1) if r.status != "failed" else ""
            w.writerow([r.source, r.student_id, r.score if r.status != "failed" else "", n, pct,
                        r.status, " | ".join(r.flags) or r.error] + r.answers)
    rows = item_analysis(results, key, letters)
    if rows:
        with open(out_dir / "item_analysis.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    review = [r for r in results if r.status != "ok"]
    with open(out_dir / "review_queue.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "status", "reasons"])
        for r in review:
            w.writerow([r.source, r.student_id, r.status, " | ".join(r.flags) or r.error])
    return {"sheets": len(results), "review": len(review),
            "failed": sum(r.status == "failed" for r in results)}
