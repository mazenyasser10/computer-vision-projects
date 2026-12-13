"""Full-word reader: segmentation + character classifier (+ optional lexicon)."""
import numpy as np
import torch

from . import preprocess as P
from .labels import LETTERS


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


class Reader:
    def __init__(self, net, lexicon=None, device="cpu", allowed=None):
        self.net, self.device = net.eval().to(device), device
        self.lexicon = list(lexicon) if lexicon else None
        # Optionally restrict to a subset of classes (e.g. 28 letters, no hamza).
        self.mask = None
        if allowed is not None:
            self.mask = torch.full((len(LETTERS),), float("-inf"))
            self.mask[list(allowed)] = 0

    @torch.no_grad()
    def classify(self, crops):
        if not crops:
            return [], np.zeros(0)
        x = torch.from_numpy(np.stack(crops)).float().div(255).unsqueeze(1).to(self.device)
        logits = self.net(x).cpu()
        if self.mask is not None:
            logits = logits + self.mask
        prob = logits.softmax(1)
        conf, idx = prob.max(1)
        return idx.tolist(), conf.numpy()

    def read(self, img, **seg_kw):
        """Return dict with per-line text, boxes, confidences, and the ink mask."""
        mask, lines = P.segment(img, **seg_kw)
        out = []
        for boxes in lines:
            crops = [P.to_model_input(mask, b) for b in boxes]
            idx, conf = self.classify(crops)
            text = "".join(LETTERS[i] for i in idx)
            corrected = self.correct(text) if self.lexicon else text
            out.append({"text": text, "corrected": corrected, "boxes": boxes, "conf": conf, "crops": crops})
        return {"mask": mask, "lines": out}

    def correct(self, text):
        """Snap to the closest lexicon word (ties -> first in list)."""
        return min(self.lexicon, key=lambda w: edit_distance(text, w))
