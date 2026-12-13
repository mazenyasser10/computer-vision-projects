"""docscan: a classical-CV document and ID card scanner (CSE381 Project 1)."""

from .detect import detect_corners
from .geometry import order_corners, rectify
from .enhance import enhance

__all__ = ["detect_corners", "order_corners", "rectify", "enhance"]
