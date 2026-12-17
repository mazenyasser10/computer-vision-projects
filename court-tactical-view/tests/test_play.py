import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from courtview import analytics as an  # noqa: E402
from courtview.play import render_frames, simulate_play  # noqa: E402
from courtview.render import court_to_canvas  # noqa: E402
from courtview.templates import get_template  # noqa: E402
from courtview.tracking import track_clip  # noqa: E402


def test_simulated_play_is_plausible():
    t = get_template("basketball")
    play = simulate_play(t, seed=1)
    assert play.pos.shape == (200, 10, 2)
    speed = np.linalg.norm(np.diff(play.pos, axis=0), axis=2) * play.fps
    assert speed.max() < 9.0  # nobody runs faster than a sprinter
    assert play.pos[..., 0].min() >= 0 and play.pos[..., 0].max() <= t.length
    assert len(play.passes) >= 3


def test_tracking_short_clip():
    t = get_template("basketball")
    play = simulate_play(t, seed=1, seconds=6.0)
    frames = list(render_frames(play, seed=1))
    res, _ = track_clip(frames, play.H, court_size=(t.length, t.width))
    P = res.positions()
    assert P.shape == play.pos.shape
    near = np.linalg.norm(P[:, :, None] - play.pos[:, None], axis=3).min(2)
    assert np.median(near) < 0.3


def test_density_and_stats():
    t = get_template("basketball")
    S, size = court_to_canvas(t, 30)
    d = an.density(np.array([[5.0, 5.0]] * 10), S, size)
    assert d.shape == (size[1], size[0]) and abs(d.max() - 1) < 1e-6
    # one player walking 10 m in 5 s along a line
    x = np.linspace(2, 12, 51)
    pos = np.stack([x, np.full_like(x, 7.5)], 1)[:, None]
    st = an.running_stats(pos, fps=10)[0]
    assert abs(st["distance_m"] - 10) < 1e-6
    assert abs(st["mean_kmh"] - 7.2) < 1e-6


def test_floor_overlay_keeps_players():
    t = get_template("basketball")
    play = simulate_play(t, seed=2, seconds=1.0)
    frame = next(render_frames(play, seed=2))
    fg = np.zeros(frame.shape[:2], np.uint8)
    fg[300:320, 600:620] = 255
    out = an.floor_overlay(frame, play.H, t, play.pos[:, :5].reshape(-1, 2), fg)
    assert out.shape == frame.shape
    assert np.array_equal(out[305:315, 605:615], frame[305:315, 605:615])
