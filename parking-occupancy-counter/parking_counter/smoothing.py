"""Temporal smoothing of per-bay decisions.

A single frame can be wrong: a car driving through the aisle clips a bay, a person walks past, a
cloud shadow sweeps over. Each bay keeps an exponential moving average of its raw decisions and
only flips state with hysteresis (on above ``on``, off below ``off``) and after being stable for
``min_hold`` frames.
"""
from __future__ import annotations

import numpy as np


class TemporalSmoother:
    def __init__(self, n_bays: int, alpha: float = 0.15, on: float = 0.7, off: float = 0.3, min_hold: int = 5):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not off < on:
            raise ValueError("off threshold must be below on threshold")
        self.alpha, self.on, self.off, self.min_hold = alpha, on, off, min_hold
        self.ema = np.zeros(n_bays)
        self.state = np.zeros(n_bays, bool)
        self._since_flip = np.full(n_bays, min_hold)
        self._initialised = False

    def update(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, float)
        if not self._initialised:  # start from the first observation instead of "all empty"
            self.ema[:] = raw
            self.state[:] = raw >= 0.5
            self._initialised = True
            return self.state.copy()
        self.ema = (1 - self.alpha) * self.ema + self.alpha * raw
        self._since_flip += 1
        can_flip = self._since_flip >= self.min_hold
        turn_on = ~self.state & (self.ema >= self.on) & can_flip
        turn_off = self.state & (self.ema <= self.off) & can_flip
        flipped = turn_on | turn_off
        self.state ^= flipped
        self._since_flip[flipped] = 0
        return self.state.copy()

    @property
    def confidence(self) -> np.ndarray:
        """How far each bay's EMA is from 0.5, scaled to 0..1."""
        return np.abs(self.ema - 0.5) * 2
