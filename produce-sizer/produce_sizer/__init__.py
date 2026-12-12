"""Photogrammetric fruit & produce sizer (CSE381, Project 8).

Pipeline: camera calibration -> reference object on the plane -> metric
rectification -> segmentation (Otsu / GrabCut / watershed split) ->
real-world size + colour-based ripeness/grade.
"""

__version__ = "0.1.0"
