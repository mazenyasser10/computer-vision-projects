"""Interactive one-time bay ROI definition.

Controls (shown in the window too):
  left click   add a corner (4 corners make a bay, or a whole row in row mode)
  r            toggle row mode: click the 4 outer corners of a row (TL, TR, BR, BL, along the row)
               and it is split into N bays, perspective-correct
  + / -        change N (bays per row)
  u            undo last bay / row
  s            save and quit          q / Esc   quit without saving
"""
from __future__ import annotations

import cv2
import numpy as np

from .bays import Bay, save_bays, subdivide_row
from .sources import first_frame

HELP = "click 4 corners | r: row mode | +/-: bays/row | u: undo | s: save | q: quit"


def define_bays(source: str, out_path: str, bays_per_row: int = 8) -> list[Bay]:
    img = cv2.imread(source) if source.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) else None
    if img is None:
        img = first_frame(source)
    h, w = img.shape[:2]
    groups: list[list[Bay]] = []
    clicks: list[tuple[int, int]] = []
    state = {"row": False, "n": bays_per_row}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    win = "define bays"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        if len(clicks) == 4:
            quad = np.array(clicks, np.int32)
            n_existing = sum(len(g) for g in groups)
            if state["row"]:
                prefix = chr(ord("A") + len([g for g in groups if len(g) > 1]) % 26)
                groups.append(subdivide_row(quad, state["n"], prefix=prefix))
            else:
                groups.append([Bay(f"P{n_existing + 1}", quad)])
            clicks.clear()
        vis = img.copy()
        for g in groups:
            for b in g:
                cv2.polylines(vis, [b.polygon], True, (0, 255, 0), 2)
                cv2.putText(vis, b.id, b.centroid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        for p in clicks:
            cv2.circle(vis, p, 4, (0, 0, 255), -1)
        mode = f"ROW mode, N={state['n']}" if state["row"] else "BAY mode"
        cv2.putText(vis, f"{mode} | {HELP}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            state["row"] = not state["row"]
            clicks.clear()
        elif k in (ord("+"), ord("=")):
            state["n"] += 1
        elif k == ord("-"):
            state["n"] = max(1, state["n"] - 1)
        elif k == ord("u"):
            if clicks:
                clicks.clear()
            elif groups:
                groups.pop()
        elif k == ord("s"):
            bays = [b for g in groups for b in g]
            save_bays(out_path, bays, (w, h))
            print(f"saved {len(bays)} bays -> {out_path}")
            break
        elif k in (ord("q"), 27):
            bays = []
            break
    cv2.destroyAllWindows()
    return bays
