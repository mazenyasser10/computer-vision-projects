"""Batch inference helpers shared by train / evaluate / predict."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (probs, labels, dataset indices)."""
    model.eval()
    probs, labels, idxs = [], [], []
    for x, y, i in loader:
        logits = model(x.to(device, non_blocking=True)).squeeze(1)
        probs.append(torch.sigmoid(logits).float().cpu())
        labels.append(y)
        idxs.append(i)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy().astype(int), torch.cat(idxs).numpy()


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
