"""Copy one real-world (PlantDoc) photo per class into samples/, shrunk to
at most 512 px, and write samples/SOURCES.md with each photo's origin and
license. Also writes a contact sheet of PlantVillage examples to
results/plantvillage_classes.jpg."""
from __future__ import annotations

import sys
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leafcls.classes import CLASSES, PLANTDOC_FOLDERS  # noqa: E402

PD = "https://github.com/pratikkayal/PlantDoc-Dataset/blob/master/test/"
# Hand-picked so the samples are plain photos, not slides with text or
# watermarks; other classes use their first file.
PREFERRED = {
    "bacterial_spot": "tomato_bacterial-speck_01_zoom.jpg",
    "early_blight": "100983448.jpg",
    "septoria_leaf_spot": "2STEM.jpg",
}


def shrink(img, max_side=512):
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def main():
    out = Path("samples")
    out.mkdir(exist_ok=True)
    rows = ["# Sample photos", "",
            "Real-world tomato-leaf photos from the **PlantDoc** test split "
            "(Singh et al., CoDS-COMAD 2020), which its authors collected from the "
            "internet and released under "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
            "Resized to at most 512 px; otherwise unchanged. The original web "
            "photographers are not recorded in the dataset.", "",
            "| File | Label | Original |", "|---|---|---|"]
    for short, folder in PLANTDOC_FOLDERS.items():
        folder_dir = Path("data/plantdoc", short)
        src = folder_dir / PREFERRED.get(short, "")
        if short not in PREFERRED or not src.exists():
            src = sorted(folder_dir.iterdir())[0]
        img = cv2.imread(str(src))
        dst = out / f"{short}.jpg"
        cv2.imwrite(str(dst), shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 85])
        url = PD + urllib.parse.quote(f"{folder}/{src.name}")
        rows.append(f"| `{dst.name}` | {short} | [{folder}/{src.name}]({url}) |")
    (out / "SOURCES.md").write_text("\n".join(rows) + "\n")

    tiles = []
    for c in CLASSES:
        p = sorted(Path("data/plantvillage", c).iterdir())[0]
        t = cv2.resize(cv2.imread(str(p)), (180, 180))
        cv2.rectangle(t, (0, 156), (180, 180), (0, 0, 0), -1)
        cv2.putText(t, c.replace("_", " ")[:24], (4, 173), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    sheet = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])
    Path("results").mkdir(exist_ok=True)
    cv2.imwrite("results/plantvillage_classes.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote samples/ and results/plantvillage_classes.jpg")


if __name__ == "__main__":
    main()
