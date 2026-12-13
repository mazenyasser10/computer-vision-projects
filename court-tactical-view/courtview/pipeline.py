"""End-to-end pipeline: image -> homography -> top-down views."""
from dataclasses import dataclass

import numpy as np

from .calibrate import estimate_homography, homography_from_points
from .lines import detect_lines
from .render import apply_h, draw_positions, draw_template, overlay_template, warp_top_down


@dataclass
class CourtView:
    H: np.ndarray  # court metres -> image px
    info: dict
    debug: dict

    def image_to_court(self, pts_px):
        return apply_h(np.linalg.inv(self.H), pts_px)

    def court_to_image(self, pts_m):
        return apply_h(self.H, pts_m)


def calibrate(img, template, manual_corners=None, floor_point=None,
              polarities=("bright", "dark"), floor_ranks=None):
    """Find the court->image homography, automatically or from 4 clicked corners.

    manual_corners: image points of the court corners in the order
    near-left (0,0), near-right (L,0), far-right (L,W), far-left (0,W).
    """
    debug = {}
    if manual_corners is not None:
        H = homography_from_points(template.corners(), manual_corners)
        return CourtView(H, {"mode": "manual"}, debug)
    # Try both paint polarities and (without a floor hint) the top floor
    # colour candidates; keep the fit whose projected template lands on paint
    # for the largest fraction of its visible length.
    if floor_ranks is None:
        floor_ranks = (0,) if floor_point is not None else (0, 1, 2)
    best = (None, {"support": -1.0}, {})
    for pol in polarities:
        for rank in floor_ranks:
            dbg = {}
            lines, lm, floor = detect_lines(img, floor_point=floor_point, polarity=pol,
                                            floor_rank=rank, debug=dbg)
            H, info = estimate_homography(lines, lm, floor, template)
            if H is None:
                continue
            info.update(mode="auto", n_lines=len(lines), polarity=pol, floor_rank=rank)
            if info["support"] > best[1]["support"]:
                best = (H, info, dbg)
    H, info, debug = best
    if H is None:
        raise RuntimeError("court not found: not enough court lines detected "
                           "(try --manual with the four corners)")
    return CourtView(H, info, debug)


def render_outputs(img, template, view, points_px=None, labels=None, ppm=30):
    """Return dict of output images: overlay, warp, tactical."""
    out = {"overlay": overlay_template(img, template, view.H),
           "warp": warp_top_down(img, template, view.H, ppm=ppm)}
    board, S = draw_template(template, ppm=ppm)
    positions = None
    if points_px is not None and len(points_px):
        positions = view.image_to_court(points_px)
        board = draw_positions(board, S, positions, labels)
        out["warp"] = draw_positions(out["warp"], S, positions, labels)
    out["tactical"] = board
    return out, positions
