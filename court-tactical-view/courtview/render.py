"""Drawing helpers: tactical diagram, top-down warp, overlays."""
import cv2
import numpy as np


def court_to_canvas(template, ppm=30, margin=1.5):
    """Similarity from court metres to diagram pixels, and the canvas size."""
    S = np.array([[ppm, 0, margin * ppm], [0, ppm, margin * ppm], [0, 0, 1]], float)
    size = (int(round((template.length + 2 * margin) * ppm)),
            int(round((template.width + 2 * margin) * ppm)))
    return S, size


def apply_h(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def draw_template(template, ppm=30, margin=1.5, line_px=None, floor=True,
                  line_color=(255, 255, 255), bg=(40, 40, 40)):
    """Clean top-down diagram of the court (the 'tactical board')."""
    S, (w, h) = court_to_canvas(template, ppm, margin)
    img = np.full((h, w, 3), bg, np.uint8)
    if floor:
        corners = apply_h(S, template.corners()).astype(np.int32)
        cv2.fillPoly(img, [corners], template.floor_bgr)
        if template.paint_bgr is not None:
            for poly in template.paint_polys:
                cv2.fillPoly(img, [apply_h(S, poly).astype(np.int32)], template.paint_bgr)
    lw = line_px or max(1, int(round(0.05 * ppm)))
    for pl in template.polylines():
        p = np.round(apply_h(S, pl) * 16).astype(np.int32)
        cv2.polylines(img, [p], False, line_color, lw, cv2.LINE_AA, shift=4)
    return img, S


def overlay_template(image, template, H, color=(255, 255, 0), thickness=2):
    """Draw the court template projected into the image with H (metres -> px)."""
    out = image.copy()
    for pl in template.polylines():
        p = apply_h(H, pl)
        if not np.all(np.isfinite(p)):
            continue
        p = np.clip(p, -1e4, 1e4)
        cv2.polylines(out, [np.round(p * 16).astype(np.int32)], False, color,
                      thickness, cv2.LINE_AA, shift=4)
    return out


def warp_top_down(image, template, H, ppm=30, margin=1.5):
    """Warp the photo itself into the top-down frame, with template lines on top."""
    S, size = court_to_canvas(template, ppm, margin)
    M = S @ np.linalg.inv(H)  # image px -> canvas px
    warped = cv2.warpPerspective(image, M, size, flags=cv2.INTER_LINEAR)
    return overlay_template(warped, template, S, color=(0, 255, 255), thickness=1)


def draw_positions(diagram, S, pts_m, labels=None, colors=None):
    """Mark court positions (metres) on a diagram whose metres->px map is S."""
    out = diagram.copy()
    px = apply_h(S, pts_m)
    for i, (x, y) in enumerate(px):
        c = colors[i] if colors else (0, 0, 255)
        cv2.circle(out, (int(round(x)), int(round(y))), 9, c, -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(x)), int(round(y))), 9, (0, 0, 0), 2, cv2.LINE_AA)
        if labels:
            cv2.putText(out, str(labels[i]), (int(x) + 11, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out
