"""Pilgrim ID & luggage-tag rectifier (CSE381 capstone, Project 9)."""
from .detect import QuadResult, draw_quad, find_quad, order_corners
from .isp import ISPConfig, binarize, enhance
from .pipeline import PipelineResult, contact_sheet, process
from .warp import estimate_size, rectify

__all__ = [
    "QuadResult", "draw_quad", "find_quad", "order_corners",
    "ISPConfig", "binarize", "enhance",
    "PipelineResult", "contact_sheet", "process",
    "estimate_size", "rectify",
]
