"""Classical baseline: hand-crafted colour/texture features + kNN.

    python train_classical.py            # train, pick k on val, test
    python train_classical.py --svm      # also report an RBF-SVM (extra)

Writes models/classical.joblib and results/classical_*.json/png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from leafcls.classes import CLASSES, PLANTDOC_FOLDERS
from leafcls.data import list_images, load_split, read_bgr
from leafcls.evaluate import report
from leafcls.features import extract


def featurize(paths):
    return np.stack(Parallel(n_jobs=-1)(delayed(lambda p: extract(read_bgr(p)))(p) for p in paths))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--data", default="data/plantvillage")
    ap.add_argument("--plantdoc", default="data/plantdoc")
    ap.add_argument("--svm", action="store_true")
    args = ap.parse_args()

    sp = load_split(args.splits, args.data)
    X = {k: featurize(p) for k, (p, _) in sp.items()}
    y = {k: lab for k, (_, lab) in sp.items()}
    print("feature dim:", X["train"].shape[1])

    best = None
    for k in [1, 3, 5, 7, 9, 15]:
        for w in ["uniform", "distance"]:
            clf = make_pipeline(StandardScaler(), KNeighborsClassifier(k, weights=w))
            acc = clf.fit(X["train"], y["train"]).score(X["val"], y["val"])
            print(f"  kNN k={k:2d} {w:8s} val acc={acc:.4f}")
            if best is None or acc > best[0]:
                best = (acc, k, w)
    _, k, w = best
    print(f"chosen k={k}, weights={w}; refit on train+val")
    Xtv, ytv = np.vstack([X["train"], X["val"]]), np.concatenate([y["train"], y["val"]])
    models = {"classical_knn": make_pipeline(StandardScaler(), KNeighborsClassifier(k, weights=w))}
    if args.svm:
        models["classical_svm"] = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))

    pd_paths, pd_y = list_images(args.plantdoc)
    Xpd = featurize(pd_paths) if pd_paths else None
    Path("models").mkdir(exist_ok=True)
    for name, clf in models.items():
        clf.fit(Xtv, ytv)
        report(f"{name}_plantvillage_test", y["test"], clf.predict(X["test"]))
        if Xpd is not None:
            present = [CLASSES.index(c) for c in PLANTDOC_FOLDERS]
            report(f"{name}_plantdoc", pd_y, clf.predict(Xpd), labels=present)
        joblib.dump(clf, f"models/{name}.joblib")


if __name__ == "__main__":
    main()
