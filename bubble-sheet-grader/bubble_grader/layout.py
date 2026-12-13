"""Geometry of the answer sheet.

Everything is defined in millimetres on an A4 page (210 x 297 mm). The same
layout object is used to *print* the template and to *read* a photographed
sheet, so the two can never drift apart.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PAGE_W_MM = 210.0
PAGE_H_MM = 297.0


@dataclass
class SheetLayout:
    num_questions: int = 60
    num_choices: int = 5
    id_digits: int = 7
    questions_per_column: int = 20

    # Corner markers: solid black squares, centres given in mm.
    marker_size_mm: float = 10.0
    marker_margin_mm: float = 15.0  # distance from page edge to marker centre
    # Small solid square next to the top-left marker, used to detect a sheet
    # that was photographed upside down / sideways.
    orient_mark_mm: tuple = (32.0, 15.0)
    orient_mark_size_mm: float = 5.0

    bubble_radius_mm: float = 2.4
    choice_pitch_mm: float = 7.0
    row_pitch_mm: float = 6.8

    id_origin_mm: tuple = (32.0, 52.0)  # centre of digit-col 0, row "0"
    id_col_pitch_mm: float = 7.0
    id_row_pitch_mm: float = 6.0

    q_origin_mm: tuple = (32.0, 130.0)  # centre of Q1 choice A
    q_column_pitch_mm: float = 60.0

    # Resolution of the rectified ("canonical") image used for reading.
    px_per_mm: float = 6.0

    # -- derived geometry -------------------------------------------------
    @property
    def choice_letters(self) -> str:
        return "ABCDEFGH"[: self.num_choices]

    @property
    def canonical_size(self) -> tuple[int, int]:
        return (round(PAGE_W_MM * self.px_per_mm), round(PAGE_H_MM * self.px_per_mm))

    def marker_centers_mm(self) -> np.ndarray:
        """TL, TR, BR, BL marker centres in mm."""
        m = self.marker_margin_mm
        return np.array(
            [[m, m], [PAGE_W_MM - m, m], [PAGE_W_MM - m, PAGE_H_MM - m], [m, PAGE_H_MM - m]],
            dtype=np.float32,
        )

    def question_bubbles_mm(self) -> np.ndarray:
        """Array (num_questions, num_choices, 2) of bubble centres in mm."""
        out = np.zeros((self.num_questions, self.num_choices, 2), np.float32)
        x0, y0 = self.q_origin_mm
        for q in range(self.num_questions):
            col, row = divmod(q, self.questions_per_column)
            for c in range(self.num_choices):
                out[q, c] = (x0 + col * self.q_column_pitch_mm + c * self.choice_pitch_mm,
                             y0 + row * self.row_pitch_mm)
        return out

    def id_bubbles_mm(self) -> np.ndarray:
        """Array (id_digits, 10, 2): digit column x value 0-9."""
        out = np.zeros((self.id_digits, 10, 2), np.float32)
        x0, y0 = self.id_origin_mm
        for d in range(self.id_digits):
            for v in range(10):
                out[d, v] = (x0 + d * self.id_col_pitch_mm, y0 + v * self.id_row_pitch_mm)
        return out

    def validate(self) -> None:
        cols = -(-self.num_questions // self.questions_per_column)
        right = self.q_origin_mm[0] + (cols - 1) * self.q_column_pitch_mm + \
            (self.num_choices - 1) * self.choice_pitch_mm
        bottom = self.q_origin_mm[1] + (min(self.num_questions, self.questions_per_column) - 1) * self.row_pitch_mm
        limit_x = PAGE_W_MM - self.marker_margin_mm - self.marker_size_mm / 2
        limit_y = PAGE_H_MM - self.marker_margin_mm - self.marker_size_mm
        if right > limit_x or bottom > limit_y:
            raise ValueError(
                f"Layout does not fit on A4: questions reach x={right:.0f}mm, y={bottom:.0f}mm. "
                "Use fewer questions/choices or a smaller pitch.")

    # -- persistence -------------------------------------------------------
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "SheetLayout":
        data = json.loads(Path(path).read_text())
        for k in ("orient_mark_mm", "id_origin_mm", "q_origin_mm"):
            if k in data:
                data[k] = tuple(data[k])
        return cls(**data)
