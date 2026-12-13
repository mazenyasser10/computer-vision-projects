"""Where does the model see manipulation evidence?

* Grad-CAM (Selvaraju et al. 2017) on the last conv block.
* Occlusion sensitivity: slide a grey patch over the crop and record how much the
  fake probability drops (the Week 12 technique from the course).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self._acts = self._grads = None
        self._h = [layer.register_forward_hook(self._fwd), layer.register_full_backward_hook(self._bwd)]

    def _fwd(self, _m, _i, out):
        self._acts = out

    def _bwd(self, _m, _gi, go):
        self._grads = go[0]

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """x: (1,3,H,W) normalised tensor. Returns (cam in [0,1] at HxW, fake prob)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logit = self.model(x).squeeze()
        self.model.zero_grad(set_to_none=True)
        logit.backward()
        w = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), float(torch.sigmoid(logit).item())

    def remove(self):
        for h in self._h:
            h.remove()


@torch.no_grad()
def occlusion_map(model, x: torch.Tensor, patch: int = 32, stride: int = 16, batch: int = 64) -> np.ndarray:
    """Drop in fake probability when each region is greyed out (0 = normalised mean)."""
    model.eval()
    _, _, H, W = x.shape
    base = torch.sigmoid(model(x)).item()
    coords = [(i, j) for i in range(0, H - patch + 1, stride) for j in range(0, W - patch + 1, stride)]
    heat = np.zeros((H, W), np.float32)
    count = np.zeros((H, W), np.float32)
    for k in range(0, len(coords), batch):
        chunk = coords[k:k + batch]
        xs = x.repeat(len(chunk), 1, 1, 1)
        for n, (i, j) in enumerate(chunk):
            xs[n, :, i:i + patch, j:j + patch] = 0
        p = torch.sigmoid(model(xs)).squeeze(1).cpu().numpy()
        for (i, j), pi in zip(chunk, p):
            heat[i:i + patch, j:j + patch] += base - pi
            count[i:i + patch, j:j + patch] += 1
    heat /= np.maximum(count, 1)
    heat = np.clip(heat, 0, None)
    return heat / (heat.max() + 1e-8)


def overlay(bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.resize(heat, (bgr.shape[1], bgr.shape[0]))
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, color, alpha, 0)
