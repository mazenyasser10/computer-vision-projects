"""End-to-end: image file -> rectified sheet -> read -> score (+ annotated image)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .grading import SheetResult, is_correct, score_sheet
from .layout import SheetLayout
from .reader import BLANK, MULTIPLE, SheetRead, Thresholds, read_sheet
from .rectify import SheetNotFound, rectify

GREEN, RED, BLUE, ORANGE = (40, 170, 40), (30, 30, 220), (220, 120, 20), (0, 140, 255)


def annotate(gray: np.ndarray, read: SheetRead, key: list[str], layout: SheetLayout,
             result: SheetResult) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    r = int(layout.bubble_radius_mm * layout.px_per_mm) + 3
    letters = layout.choice_letters
    for q, k in enumerate(key):
        qr = read.questions[q]
        centers = read.centers_px[q]
        for c, L in enumerate(letters):
            p = tuple(int(v) for v in centers[c])
            chosen = qr.ratios[c] >= (read.thresholds[1] if read.thresholds else 0.2)
            if L in k and is_correct(qr.answer, k):
                cv2.circle(img, p, r, GREEN, 3)
            elif L in k:
                cv2.circle(img, p, r, BLUE, 2)
            elif chosen:
                cv2.circle(img, p, r, RED, 3)
        if qr.flag:
            x, y = centers[-1]
            cv2.putText(img, "?" if qr.flag == "ambiguous" else "!!", (int(x + 2 * r), int(y + r // 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, ORANGE, 2, cv2.LINE_AA)
    for d, ch in enumerate(read.student_id):
        if ch.isdigit():
            p = tuple(int(v) for v in read.id_centers_px[d, int(ch)])
            cv2.circle(img, p, r, BLUE, 2)
    W = img.shape[1]
    status = f"ID {read.student_id}   score {result.score}/{len(key)}   {result.status.upper()}"
    cv2.rectangle(img, (0, img.shape[0] - 60), (W, img.shape[0]), (255, 255, 255), -1)
    cv2.putText(img, status, (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                ORANGE if result.flags else GREEN, 2, cv2.LINE_AA)
    return img


def grade_image(path: str | Path, key: list[str], layout: SheetLayout,
                thresholds: Thresholds | None = None, annotate_dir: Path | None = None
                ) -> tuple[SheetResult, SheetRead | None]:
    path = Path(path)
    image = cv2.imread(str(path))
    if image is None:
        return SheetResult(path.name, "", [""] * len(key), [False] * len(key), [], "failed",
                           "could not read image"), None
    try:
        rect = rectify(image, layout)
    except SheetNotFound as e:
        return SheetResult(path.name, "", [""] * len(key), [False] * len(key), [], "failed",
                           f"sheet not found: {e}"), None
    read = read_sheet(rect.image, layout, thresholds)
    if read.bubble_detect_rate < 0.5:
        return SheetResult(path.name, "", [""] * len(key), [False] * len(key), [], "failed",
                           f"template did not line up ({read.bubble_detect_rate:.0%} of bubbles found); "
                           "are all 4 corner squares in the photo?"), read
    result = score_sheet(path.name, read, key)
    if annotate_dir is not None:
        annotate_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotate_dir / f"{path.stem}_graded.jpg"),
                    annotate(rect.image, read, key, layout, result), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return result, read
