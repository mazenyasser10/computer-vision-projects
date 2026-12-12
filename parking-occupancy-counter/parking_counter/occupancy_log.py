"""Stretch goal: log occupancy over a day and chart the occupancy rate.

The log is a plain CSV with one row per logging interval:

    timestamp,occupied,total,rate,occupied_bays,free_bays
    2026-12-12T08:00:00,3,6,0.5000,A1 A4 B2,A2 A3 B1
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


class OccupancyLogger:
    def __init__(self, path: str | Path, bay_ids: list[str], interval_s: float = 60.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.bay_ids = bay_ids
        self.interval = timedelta(seconds=interval_s)
        self._next: datetime | None = None
        self._f = self.path.open("w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(["timestamp", "occupied", "total", "rate", "occupied_bays", "free_bays"])

    def log(self, ts: datetime, state: np.ndarray, force: bool = False) -> bool:
        if not force and self._next is not None and ts < self._next:
            return False
        occ = [b for b, s in zip(self.bay_ids, state) if s]
        free = [b for b, s in zip(self.bay_ids, state) if not s]
        n = len(self.bay_ids)
        self._w.writerow(
            [ts.isoformat(timespec="seconds"), len(occ), n, f"{len(occ) / n:.4f}", " ".join(occ), " ".join(free)]
        )
        self._f.flush()
        self._next = ts + self.interval
        return True

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_log(path: str | Path) -> tuple[list[datetime], np.ndarray, list[str], np.ndarray]:
    """Return (timestamps, rate, bay_ids, occupancy_matrix[time, bay])."""
    rows = list(csv.DictReader(Path(path).open()))
    if not rows:
        raise ValueError(f"{path} has no rows")
    ts = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    rate = np.array([float(r["rate"]) for r in rows])
    ids: list[str] = []
    for r in rows:
        for b in r["occupied_bays"].split() + r.get("free_bays", "").split():
            if b not in ids:
                ids.append(b)
    ids.sort(key=lambda s: (len(s), s))
    mat = np.zeros((len(rows), len(ids)), bool)
    col = {b: i for i, b in enumerate(ids)}
    for t, r in enumerate(rows):
        for b in r["occupied_bays"].split():
            mat[t, col[b]] = True
    return ts, rate, ids, mat


def plot_occupancy(log_path: str | Path, out_path: str | Path, title: str = "Parking occupancy") -> Path:
    """Two-panel chart: occupancy rate over time, and a per-bay occupied/free timeline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    ts, rate, ids, mat = read_log(log_path)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]}, constrained_layout=True
    )
    ax1.plot(ts, rate * 100, color="#2a6fdb", lw=1.8)
    ax1.fill_between(ts, rate * 100, color="#2a6fdb", alpha=0.12)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Occupied (%)")
    ax1.grid(alpha=0.3)
    peak = int(np.argmax(rate))
    ax1.annotate(
        f"peak {rate[peak] * 100:.0f}% at {ts[peak]:%H:%M}",
        (ts[peak], rate[peak] * 100),
        xytext=(10, -18),
        textcoords="offset points",
        fontsize=9,
    )
    ax1.set_title(f"{title}  (mean {rate.mean() * 100:.0f}%)")

    if ids:
        x0, x1 = mdates.date2num(ts[0]), mdates.date2num(ts[-1])
        ax2.imshow(
            mat.T, aspect="auto", interpolation="nearest", cmap="RdYlGn_r", vmin=0, vmax=1,
            extent=(x0, x1, len(ids) - 0.5, -0.5),
        )
        ax2.set_yticks(range(len(ids)))
        ax2.set_yticklabels(ids, fontsize=7)
    ax2.set_ylabel("Bay (red = occupied)")
    ax2.xaxis_date()
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_xlabel("Time")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
