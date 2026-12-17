"""Printable markers, calibration board, and a sample image target.

Everything is rendered at a known DPI so that, printed at 100 % scale ("actual
size", not "fit to page"), the black square of an ArUco marker measures
exactly ``marker_length_m``. Always check with a ruler after printing and put
the measured value in exhibits.json; a 5 % size error is a 5 % distance error.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .calibration import DEFAULT_BOARD, get_dictionary, make_charuco_board

MM_PER_INCH = 25.4


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def aruco_tile(marker_id: int, dictionary: str, length_m: float, dpi: int = 300,
               caption: str | None = None) -> np.ndarray:
    """One marker with a white quiet zone and a caption, sized for print."""
    side = mm_to_px(length_m * 1000, dpi)
    marker = cv2.aruco.generateImageMarker(get_dictionary(dictionary), marker_id, side, borderBits=1)
    quiet = mm_to_px(max(8.0, length_m * 1000 * 0.15), dpi)  # >= 1 module of white around it
    cap_h = mm_to_px(12, dpi)
    tile = np.full((side + 2 * quiet + cap_h, side + 2 * quiet), 255, np.uint8)
    tile[quiet:quiet + side, quiet:quiet + side] = marker
    text = caption or f"id {marker_id}  {dictionary}  {length_m * 100:.1f} cm"
    scale = dpi / 300 * 0.9
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(tile, text, ((tile.shape[1] - tw) // 2, quiet + side + (cap_h + th) // 2 + quiet // 3),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 90, 2, cv2.LINE_AA)
    return tile


def a4_sheet(tiles: list[np.ndarray], dpi: int = 300, margin_mm: float = 12) -> list[np.ndarray]:
    """Pack tiles row by row onto A4 pages."""
    W, H = mm_to_px(210, dpi), mm_to_px(297, dpi)
    m = mm_to_px(margin_mm, dpi)
    pages, page = [], np.full((H, W), 255, np.uint8)
    x, y, row_h = m, m, 0
    for t in tiles:
        th, tw = t.shape
        if tw > W - 2 * m or th > H - 2 * m:
            raise ValueError("Marker too large for A4; print it on its own")
        if x + tw > W - m:
            x, y, row_h = m, y + row_h, 0
        if y + th > H - m:
            pages.append(page)
            page = np.full((H, W), 255, np.uint8)
            x, y, row_h = m, m, 0
        page[y:y + th, x:x + tw] = t
        x += tw
        row_h = max(row_h, th)
    pages.append(page)
    return pages


def charuco_page(dpi: int = 300, **board_kw) -> np.ndarray:
    kw = {**DEFAULT_BOARD, **board_kw}
    board = make_charuco_board(**kw)
    W = mm_to_px(kw["squares_x"] * kw["square_m"] * 1000, dpi)
    H = mm_to_px(kw["squares_y"] * kw["square_m"] * 1000, dpi)
    img = board.generateImage((W, H), marginSize=0, borderBits=1)
    page = np.full((mm_to_px(210, dpi), mm_to_px(297, dpi)), 255, np.uint8)  # A4 landscape
    y0, x0 = (page.shape[0] - H) // 2, (page.shape[1] - W) // 2
    page[y0:y0 + H, x0:x0 + W] = img
    text = (f"ChArUco {kw['squares_x']}x{kw['squares_y']}  square {kw['square_m'] * 1000:.0f} mm  "
            f"marker {kw['marker_m'] * 1000:.0f} mm  {kw['dictionary']}  print at 100%")
    cv2.putText(page, text, (x0, y0 + H + mm_to_px(8, dpi)), cv2.FONT_HERSHEY_SIMPLEX,
                dpi / 300 * 0.8, 90, 2, cv2.LINE_AA)
    return page


def sample_image_target(width_px: int = 800, seed: int = 7) -> np.ndarray:
    """A procedurally drawn 'exhibit poster' with plenty of ORB-friendly texture.

    Stand-in for a real label/poster photo; any flat, textured scan can replace it.
    """
    rng = np.random.default_rng(seed)
    h = int(width_px * 0.7)
    img = np.full((h, width_px, 3), 235, np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        kind = rng.integers(0, 3)
        p = rng.integers(0, [width_px, h])
        if kind == 0:
            cv2.circle(img, tuple(int(v) for v in p), int(rng.integers(8, 60)), c, -1, cv2.LINE_AA)
        elif kind == 1:
            q = p + rng.integers(-120, 120, 2)
            cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in q), c, -1)
        else:
            pts = (p + rng.integers(-80, 80, (3, 2))).astype(np.int32)
            cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (width_px - 1, h - 1), (30, 30, 30), 8)
    cv2.putText(img, "CAMPUS EXHIBIT", (30, h - 30), cv2.FONT_HERSHEY_DUPLEX, 1.6, (20, 20, 20), 3, cv2.LINE_AA)
    return img


def save_print(images: list[np.ndarray], path: Path, dpi: int = 300) -> None:
    """Save as PNG(s) and, if Pillow is installed, a multi-page PDF with DPI set."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    for i, im in enumerate(images):
        p = path.with_name(f"{path.stem}{'' if len(images) == 1 else f'_p{i + 1}'}.png")
        if Image is not None:
            Image.fromarray(im).save(p, dpi=(dpi, dpi))
        else:
            cv2.imwrite(str(p), im)
    if Image is not None:
        pil = [Image.fromarray(im).convert("RGB") for im in images]
        pil[0].save(path.with_suffix(".pdf"), save_all=True, append_images=pil[1:], resolution=dpi)
