"""Classical baseline: edge/texture density as a proxy for crowd density.

The image is cut into square cells. For each cell we measure how "busy" it is
(edge pixels, gradient energy, corners, fine texture) and a regressor learns how
many heads that busy-ness corresponds to. The image count is the sum over cells.
No deep learning; this is the Week 4 style baseline the brief asks for.
"""
from __future__ import annotations

import cv2
import numpy as np

CELL = 64  # pixels

FEATURE_NAMES = [
    "edge_density", "grad_mean", "grad_std", "lap_var_log", "corners",
    "hf_energy", "gray_std", "sat_mean", "row_frac",
]


def _maps(img_bgr: np.ndarray):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    hf = np.abs(gray.astype(np.float32) - cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32))
    corners = np.zeros(gray.shape, np.float32)
    for kp in cv2.FastFeatureDetector_create(threshold=25).detect(gray, None):
        x, y = int(kp.pt[0]), int(kp.pt[1])
        corners[y, x] += 1
    sat = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    return gray.astype(np.float32), edges.astype(np.float32), mag, lap, hf, corners, sat


def cell_features(img_bgr: np.ndarray, cell: int = CELL):
    """Return (features [n_rows, n_cols, F], grid shape). Partial border cells are dropped."""
    gray, edges, mag, lap, hf, corners, sat = _maps(img_bgr)
    h, w = gray.shape
    nr, nc = h // cell, w // cell
    feats = np.zeros((nr, nc, len(FEATURE_NAMES)), np.float32)
    for r in range(nr):
        for c in range(nc):
            sl = (slice(r * cell, (r + 1) * cell), slice(c * cell, (c + 1) * cell))
            feats[r, c] = [
                edges[sl].mean(),
                mag[sl].mean() / 255.0,
                mag[sl].std() / 255.0,
                np.log1p(lap[sl].var()),
                corners[sl].sum(),
                hf[sl].mean(),
                gray[sl].std() / 255.0,
                sat[sl].mean() / 255.0,
                (r + 0.5) / nr,  # vertical position: a cheap perspective cue
            ]
    return feats, (nr, nc)


def cell_targets(dens: np.ndarray, grid: tuple[int, int], cell: int = CELL) -> np.ndarray:
    nr, nc = grid
    d = dens[:nr * cell, :nc * cell]
    return d.reshape(nr, cell, nc, cell).sum(axis=(1, 3))


class ClassicalCounter:
    """Per-cell regressor over hand-crafted edge/texture features."""

    def __init__(self, kind: str = "gbr", cell: int = CELL):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.kind, self.cell = kind, cell
        if kind == "ridge":
            self.model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        else:
            self.model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                       max_leaf_nodes=31, l2_regularization=1.0)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict_grid(self, img_bgr: np.ndarray) -> np.ndarray:
        feats, grid = cell_features(img_bgr, self.cell)
        pred = self.model.predict(feats.reshape(-1, feats.shape[-1])).reshape(grid)
        return np.clip(pred, 0, None)

    def predict_density(self, img_bgr: np.ndarray) -> np.ndarray:
        """Full-resolution density map: each cell's count spread over the cell, lightly
        smoothed. Partial border cells borrow the nearest full cell's density."""
        grid = self.predict_grid(img_bgr)
        h, w = img_bgr.shape[:2]
        c = self.cell
        per_px = np.kron(grid, np.ones((c, c), np.float32)) / (c * c)
        per_px = cv2.copyMakeBorder(per_px, 0, h - per_px.shape[0], 0, w - per_px.shape[1],
                                    cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(per_px, (0, 0), c / 4).astype(np.float32)

    def count(self, img_bgr: np.ndarray) -> float:
        return float(self.predict_density(img_bgr).sum())
