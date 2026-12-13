"""Stretch goal: ripeness / grade from colour, plus size classes.

Two ways to grade:

1. Rule-based profiles (below). Thresholds are first guesses from the
   literature and MUST be re-tuned on your own photos and lighting; they are
   marked GUESS. They use CIELAB hue angle h_ab = atan2(b*, a*), which goes
   from ~120 deg (green) through ~90 (yellow) and ~60 (orange) to ~35-45 (red)
   and is fairly robust to brightness changes.
2. A learned nearest-centroid classifier (`train_centroids`) fitted on a CSV
   of measured items that you labelled by hand. This is the recommended path
   once you have ~20+ labelled items per class.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

COLOR_FEATURES = ("L_mean", "a_mean", "b_mean", "chroma_mean", "hue_ab_deg", "L_std",
                  "red_frac", "green_frac", "dark_frac")


def color_features(bgr: np.ndarray, mask: np.ndarray) -> dict:
    """Colour statistics of the masked item in CIELAB (L in 0..100, a/b signed)."""
    # erode a little so boundary pixels (mixed with background) don't bias colour
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = cv2.erode(mask, k)
    if (inner > 0).sum() < 30:
        inner = mask
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = lab[inner > 0]
    L = px[:, 0] * 100.0 / 255.0
    a = px[:, 1] - 128.0
    b = px[:, 2] - 128.0
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    # specular highlights are near-white: drop the brightest 3 % for hue stats
    keep = L < np.percentile(L, 97)
    am, bm = float(a[keep].mean()), float(b[keep].mean())
    return {
        "L_mean": float(L.mean()),
        "a_mean": am,
        "b_mean": bm,
        "chroma_mean": float(np.hypot(a, b).mean()),
        "hue_ab_deg": float(np.degrees(np.arctan2(bm, am)) % 360.0),
        "L_std": float(L.std()),
        "red_frac": float(((hue < 55) | (hue > 340)).mean()),
        "green_frac": float(((hue > 95) & (hue < 180)).mean()),
        "dark_frac": float((L < 30).mean()),
    }


# ---------------------------------------------------------------------------
# Rule-based profiles. All numbers are GUESSES to be tuned on real photos.
# ---------------------------------------------------------------------------

def _tomato_stage(f: dict) -> str:
    # Loosely follows the USDA 6-stage tomato colour chart
    # (green, breaker, turning, pink, light red, red). GUESS thresholds.
    h = f["hue_ab_deg"]
    if f["green_frac"] > 0.9 or h > 100:
        return "green"
    if f["green_frac"] > 0.6:
        return "breaker"
    if f["red_frac"] < 0.3:
        return "turning"
    if f["red_frac"] < 0.6:
        return "pink"
    if f["red_frac"] < 0.9 or h > 50:
        return "light red"
    return "red"


def _date_stage(f: dict) -> str:
    # Date-palm fruit stages: Kimri (green) -> Khalal (yellow/red, hard)
    # -> Rutab (soft, partly browned) -> Tamr (dark brown, dry). GUESS.
    if f["green_frac"] > 0.5:
        return "kimri"
    if f["dark_frac"] > 0.6 or (f["L_mean"] < 32 and f["chroma_mean"] < 25):
        return "tamr"
    if f["chroma_mean"] > 35 and f["L_mean"] > 45:
        return "khalal"
    return "rutab"


def _size_class(value_mm: float, classes: list[tuple[str, float]]) -> str:
    """classes: ascending list of (name, minimum size in mm)."""
    label = "undersize"
    for name, lo in classes:
        if value_mm >= lo:
            label = name
    return label


PROFILES: dict[str, dict] = {
    "tomato": {
        # USDA fresh tomato size designations use the minimum diameter;
        # approx. metric values, GUESS - check the current standard.
        "size_key": "width_mm",
        "size_classes": [("small", 54.0), ("medium", 58.0), ("large", 64.0), ("extra large", 70.0)],
        "stage": _tomato_stage,
    },
    "date": {
        # Grade by fruit length. GUESS - commercial grading is often by
        # count per kg / variety; adapt to the variety you measure.
        "size_key": "length_mm",
        "size_classes": [("small", 25.0), ("medium", 32.0), ("large", 40.0), ("jumbo", 48.0)],
        "stage": _date_stage,
    },
    "generic": {
        "size_key": "equiv_diameter_mm",
        "size_classes": [("small", 0.0), ("medium", 40.0), ("large", 65.0)],
        "stage": None,
    },
}


def grade_rule_based(profile: str, meas: dict, feats: dict) -> dict:
    p = PROFILES[profile]
    out = {"size_class": _size_class(meas[p["size_key"]], p["size_classes"])}
    if p["stage"] is not None:
        out["ripeness"] = p["stage"](feats)
    return out


# ---------------------------------------------------------------------------
# Learned grader: standardised nearest centroid (tiny, dependency-free).
# ---------------------------------------------------------------------------

def train_centroids(csv_path: str | Path, label_col: str = "label",
                    features: tuple[str, ...] = COLOR_FEATURES) -> dict:
    """Fit a nearest-centroid classifier on a CSV written by `measure`
    after you add a `label` column (leave it empty to skip a row)."""
    rows = []
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get(label_col, "").strip():
                rows.append(r)
    if not rows:
        raise ValueError(f"No labelled rows (column {label_col!r}) in {csv_path}")
    X = np.array([[float(r[f]) for f in features] for r in rows])
    y = np.array([r[label_col].strip() for r in rows])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    labels = sorted(set(y.tolist()))
    cents = {c: Z[y == c].mean(0).tolist() for c in labels}
    # leave-one-out accuracy as a quick sanity check
    correct = 0
    for i in range(len(Z)):
        best, bd = None, np.inf
        for c in labels:
            m = y == c
            m[i] = False
            if not m.any():
                continue
            d = np.linalg.norm(Z[i] - Z[m].mean(0))
            if d < bd:
                best, bd = c, d
        correct += best == y[i]
    return {
        "features": list(features), "mean": mu.tolist(), "std": sd.tolist(),
        "centroids": cents, "n": int(len(y)), "loo_accuracy": correct / len(y),
    }


def predict_centroids(model: dict, feats: dict) -> tuple[str, float]:
    z = (np.array([feats[f] for f in model["features"]]) - model["mean"]) / model["std"]
    d = {c: float(np.linalg.norm(z - np.array(v))) for c, v in model["centroids"].items()}
    best = min(d, key=d.get)
    return best, d[best]


def save_model(model: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2))


def load_model(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
