"""Virtual counting lines and per-class tallies.

A junction has several approaches, so any number of named lines can be defined. A track is
counted on a line when the segment between two of its consecutive centroids crosses the line
segment. The side it came from gives the direction: "+" when it moves to the left of the
direction p1 -> p2 (image coordinates, y down), "-" otherwise.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

Point = tuple[float, float]


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p: Point, q: Point, a: Point, b: Point) -> bool:
    """True if moving from p to q crosses segment a-b.

    A point exactly on the line counts as being on the "-" side, so a track that stops on the
    line and moves on is counted exactly once.
    """
    if (_cross(a, b, p) > 0) == (_cross(a, b, q) > 0):
        return False
    d3, d4 = _cross(p, q, a), _cross(p, q, b)
    return d3 * d4 <= 0


@dataclass
class CountingLine:
    name: str
    p1: Point
    p2: Point

    def crossing(self, prev: Point, cur: Point) -> str | None:
        """Return '+' / '-' if prev->cur crosses this line, else None."""
        if not segments_intersect(prev, cur, self.p1, self.p2):
            return None
        return "+" if _cross(self.p1, self.p2, cur) < 0 else "-"


@dataclass
class CrossingEvent:
    frame: int
    time_s: float
    track_id: int
    line: str
    direction: str
    label: str
    confidence: float
    speed_kmh: float | None = None


@dataclass
class LineCounter:
    lines: list[CountingLine]
    # per (line, direction, class) count
    tallies: dict[tuple[str, str, str], int] = field(default_factory=lambda: defaultdict(int))
    events: list[CrossingEvent] = field(default_factory=list)
    _seen: set[tuple[int, str]] = field(default_factory=set)

    def check(self, track_id: int, prev: Point, cur: Point) -> list[tuple[CountingLine, str]]:
        """Crossings for one track step; each track is counted at most once per line."""
        hits = []
        for ln in self.lines:
            if (track_id, ln.name) in self._seen:
                continue
            d = ln.crossing(prev, cur)
            if d:
                self._seen.add((track_id, ln.name))
                hits.append((ln, d))
        return hits

    def record(self, ev: CrossingEvent) -> None:
        self.events.append(ev)
        self.tallies[(ev.line, ev.direction, ev.label)] += 1

    def relabel(self, track_id: int, label: str, conf: float) -> None:
        """Update the class of events already logged for a track (label refined later)."""
        for ev in self.events:
            if ev.track_id == track_id and ev.label != label:
                self.tallies[(ev.line, ev.direction, ev.label)] -= 1
                ev.label, ev.confidence = label, conf
                self.tallies[(ev.line, ev.direction, ev.label)] += 1

    def totals_by_class(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for (_, _, cls), n in self.tallies.items():
            out[cls] += n
        return {k: v for k, v in sorted(out.items()) if v}

    def summary(self) -> dict:
        per_line: dict = {}
        for (line, d, cls), n in sorted(self.tallies.items()):
            if n:
                per_line.setdefault(line, {}).setdefault(d, {})[cls] = n
        return {"total": sum(self.totals_by_class().values()),
                "by_class": self.totals_by_class(), "by_line": per_line}


def load_lines(path: str | Path) -> tuple[list[CountingLine], dict]:
    """Load a scene config: {"lines": [{"name", "p1", "p2"}], "roi": [...], "homography": {...}}."""
    cfg = json.loads(Path(path).read_text())
    lines = [CountingLine(l["name"], tuple(l["p1"]), tuple(l["p2"])) for l in cfg["lines"]]
    return lines, cfg
