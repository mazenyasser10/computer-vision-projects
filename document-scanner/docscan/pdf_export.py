"""Batch scans -> one PDF. Searchable (OCR text layer) when Tesseract is installed."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def tesseract_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def _to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def write_pdf(pages: list[np.ndarray], out_path: str | Path, lang: str = "eng",
              searchable: bool = True, dpi: int = 200) -> bool:
    """Write pages to a PDF. Returns True if the PDF has an OCR text layer.

    `lang` takes Tesseract codes, e.g. "eng", "ara", "eng+ara" (needs the
    tesseract-ocr-ara language pack for Arabic).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not pages:
        raise ValueError("no pages to write")

    if searchable and tesseract_available():
        import pytesseract
        from pypdf import PdfReader, PdfWriter

        writer = PdfWriter()
        for img in pages:
            pdf_bytes = pytesseract.image_to_pdf_or_hocr(
                _to_pil(img), lang=lang, extension="pdf", config=f"--dpi {dpi}")
            for page in PdfReader(io.BytesIO(pdf_bytes)).pages:
                writer.add_page(page)
        with open(out_path, "wb") as f:
            writer.write(f)
        return True

    ims = [_to_pil(p).convert("RGB") for p in pages]
    ims[0].save(out_path, save_all=True, append_images=ims[1:], resolution=dpi)
    return False
