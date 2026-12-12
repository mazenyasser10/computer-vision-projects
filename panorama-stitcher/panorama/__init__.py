"""Landmark & Campus Panorama Stitcher (CSE381 Project 3).

Pipeline: SIFT/ORB features -> ratio-test matching -> RANSAC homography ->
inverse warping -> feather or multi-band blending, for N unordered images.
"""
from .pipeline import StitchResult, stitch

__all__ = ["stitch", "StitchResult"]
