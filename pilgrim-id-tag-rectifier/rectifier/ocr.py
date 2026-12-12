"""Stretch goal: OCR the rectified card with Tesseract and score it against ground truth."""
from __future__ import annotations

import re

import cv2
import numpy as np


def tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def run_ocr(img: np.ndarray, lang: str = "eng", psm: int = 6) -> str:
    """OCR a BGR or grey image. psm 6 = 'assume a single uniform block of text'."""
    import pytesseract  # imported lazily so the rest of the package works without it

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    return pytesseract.image_to_string(rgb, lang=lang, config=f"--psm {psm}")


def normalize(text: str) -> str:
    """Upper-case and collapse all whitespace to single spaces, so layout differences don't count."""
    return re.sub(r"\s+", " ", text.upper()).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    """Character error rate = edit distance / len(truth), on normalised text."""
    p, t = normalize(pred), normalize(truth)
    if not t:
        return 0.0 if not p else 1.0
    return levenshtein(p, t) / len(t)


def char_accuracy(pred: str, truth: str) -> float:
    """1 - CER, floored at 0 (CER can exceed 1 when OCR hallucinates lots of text)."""
    return max(0.0, 1.0 - cer(pred, truth))


def mean_confidence(img: np.ndarray, lang: str = "eng", psm: int = 6) -> float:
    import pytesseract

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    d = pytesseract.image_to_data(rgb, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, t in zip(d["conf"], d["text"]) if t.strip() and float(c) >= 0]
    return float(np.mean(confs)) * min(1.0, len(confs) / 5) if confs else 0.0


def auto_orient(img: np.ndarray, lang: str = "eng") -> tuple[np.ndarray, int]:
    """Rotate by 0/90/180/270 degrees, whichever Tesseract reads most confidently.

    Corner ordering only guarantees TL is the top-left *in the photo*, so a card
    photographed upside down comes out upside down. Returns (image, degrees rotated clockwise).
    """
    rots = {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
            180: cv2.rotate(img, cv2.ROTATE_180), 270: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}
    best = max(rots, key=lambda k: mean_confidence(rots[k], lang))
    return rots[best], best


def confident_words(img: np.ndarray, min_conf: float = 80.0, min_len: int = 3, lang: str = "eng",
                    psm: int = 11) -> list[str]:
    """Words Tesseract reads with high confidence (used as reference text for specimen cards).

    psm 11 = sparse text, which suits ID cards (scattered fields, photos, guilloche patterns).
    """
    import pytesseract

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    d = pytesseract.image_to_data(rgb, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    out = []
    for t, c in zip(d["text"], d["conf"]):
        w = re.sub(r"[^\w]", "", t).upper()
        if len(w) >= min_len and float(c) >= min_conf:
            out.append(w)
    return out


def word_recall(pred: str, words: list[str]) -> float:
    """Fraction of reference words that appear in the OCR output (order-free)."""
    if not words:
        return 0.0
    got = {re.sub(r"[^\w]", "", t).upper() for t in pred.split()}
    return sum(w in got for w in words) / len(words)
