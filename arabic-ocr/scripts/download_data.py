"""Download the public datasets into arabic-ocr/data/ (git-ignored).

* AHCD  - Arabic Handwritten Characters Dataset (El-Sawy, Loey & El-Bakry, 2017):
          16,800 isolated letters, 28 classes, 32x32. The canonical copy is on Kaggle
          (mloey1/ahcd1); Kaggle needs a login, so by default we fetch the same four CSVs
          from a public GitHub mirror. Use --kaggle to use the Kaggle CLI instead.
* Hijja - (Altwaijry et al., 2020, Neural Computing and Applications) 47,434 letters
          written by children aged 7-12, 29 classes incl. hamza, all letter forms
          (isolated/initial/medial/final). Official repo: github.com/israksu/Hijja2
"""
import argparse
import subprocess
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

AHCD_MIRROR = "https://raw.githubusercontent.com/yogeshjadhav7/arabic-handwriting-recognition/master/dataset/"
AHCD_FILES = ["csvTrainImages 13440x1024.csv", "csvTrainLabel 13440x1.csv",
              "csvTestImages 3360x1024.csv", "csvTestLabel 3360x1.csv"]
HIJJA_ZIP = "https://raw.githubusercontent.com/israksu/Hijja2/master/CSV.zip"


def fetch(url, dest):
    if dest.exists():
        print("exists:", dest)
        return
    print("downloading", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def ahcd(kaggle=False):
    d = DATA / "ahcd"
    if kaggle:
        subprocess.run(["kaggle", "datasets", "download", "-d", "mloey1/ahcd1", "-p", str(d), "--unzip"], check=True)
        return
    for f in AHCD_FILES:
        fetch(AHCD_MIRROR + urllib.parse.quote(f), d / f)


def hijja():
    d = DATA / "hijja"
    z = d / "CSV.zip"
    fetch(HIJJA_ZIP, z)
    with zipfile.ZipFile(z) as zf:
        for name in ["X_train.csv", "y_train.csv", "X_test.csv", "y_test.csv"]:
            if not (d / name).exists():
                zf.extract(name, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ahcd", "hijja"])
    ap.add_argument("--kaggle", action="store_true", help="download AHCD with the Kaggle CLI")
    a = ap.parse_args()
    if a.only in (None, "ahcd"):
        ahcd(a.kaggle)
    if a.only in (None, "hijja"):
        hijja()
    print("done ->", DATA)
