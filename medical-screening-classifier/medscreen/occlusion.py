"""Occlusion-sensitivity maps (Zeiler & Fergus, 2014).

Slide a grey patch over the image; at each position record how much the
model's probability for the target class drops. Big drop = the model relied
on that region. Model-agnostic: needs only forward passes.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def occlusion_map(net, x: torch.Tensor, target: int = 1, patch: int = 32,
                  stride: int = 16, fill: float = 0.0, batch_size: int = 64) -> np.ndarray:
    """x: normalised image tensor of shape (3, H, W). Returns an (H, W) map of
    probability drops (positive = region supports ``target``).

    ``fill=0`` is the dataset mean after ImageNet normalisation, i.e. a neutral grey.
    """
    device = next(net.parameters()).device
    x = x.to(device)
    _, H, W = x.shape
    base = F.softmax(net(x[None]), dim=1)[0, target].item()

    ys = list(range(0, max(H - patch, 0) + 1, stride))
    xs = list(range(0, max(W - patch, 0) + 1, stride))
    coords = [(y, xx) for y in ys for xx in xs]

    heat = torch.zeros(H, W, device=device)
    count = torch.zeros(H, W, device=device)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = x[None].repeat(len(chunk), 1, 1, 1)
        for k, (y, xx) in enumerate(chunk):
            batch[k, :, y:y + patch, xx:xx + patch] = fill
        probs = F.softmax(net(batch), dim=1)[:, target]
        for k, (y, xx) in enumerate(chunk):
            heat[y:y + patch, xx:xx + patch] += base - probs[k]
            count[y:y + patch, xx:xx + patch] += 1
    heat = heat / count.clamp(min=1)
    return heat.cpu().numpy()


def overlay(gray_img: np.ndarray, heat: np.ndarray, alpha: float = 0.45):
    """Return an RGB uint8 overlay of a (H, W) heat map on a grayscale image."""
    import matplotlib
    g = gray_img.astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-8)
    lim = max(abs(heat.min()), abs(heat.max()), 1e-8)
    h = matplotlib.colormaps["RdBu_r"]((heat / lim + 1) / 2)[..., :3]   # red = supports pneumonia
    rgb = (1 - alpha) * np.stack([g] * 3, -1) + alpha * h
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
