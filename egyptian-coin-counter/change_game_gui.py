"""Count your change, in a window.

The same game as change_game.py, with buttons instead of the terminal: pick a level,
press Play, count the coins, type the amount and press "Honest" or "Short-changed"
before the timer runs out. The coin counter plays every round as your rival.

    python change_game_gui.py

On Windows you can also double-click play_change_game.bat, which sets everything up
the first time.
"""

from __future__ import annotations

import base64
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from coin_counter.currency import format_money, get_rates  # noqa: E402
from coin_counter.game import LEVELS, coins_for_level, make_round, parse_amount, score_answer  # noqa: E402
from coin_counter.pipeline import CoinCounter, annotate  # noqa: E402
from make_synthetic import make_image  # noqa: E402

VIEW_W, VIEW_H = 880, 660
BG = "#1e1f24"
FG = "#f2f2f2"
ACCENT = "#e8b730"
GOOD = "#5cc96b"
BAD = "#e5534b"


def to_photo(img_bgr: np.ndarray) -> tk.PhotoImage:
    """OpenCV image -> Tk image without extra dependencies (Tk reads PNG natively)."""
    scale = min(VIEW_W / img_bgr.shape[1], VIEW_H / img_bgr.shape[0])
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", small)
    return tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"))


class ChangeGame(tk.Tk):
    def __init__(self, seed: int | None = None):
        super().__init__()
        self.title("Count your change")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.rng = np.random.default_rng(seed)
        self.counter = CoinCounter()
        self.rates = get_rates()
        self.level = tk.StringVar(value="medium")
        self.n_rounds = tk.IntVar(value=5)
        self.answer = tk.StringVar()
        self._timer_job = None
        self._build()
        self._show_welcome()

    # ---------- layout ----------
    def _build(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 12, "bold"), padding=8)
        style.configure("Play.TButton", background=ACCENT, foreground="#000")
        style.configure("Good.TButton", background=GOOD, foreground="#000")
        style.configure("Bad.TButton", background=BAD, foreground="#000")
        style.configure("TCombobox", padding=4)

        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=12, pady=(12, 6))
        tk.Label(top, text="COUNT YOUR CHANGE", font=("Segoe UI", 18, "bold"), fg=ACCENT, bg=BG).pack(side="left")
        self.score_lbl = tk.Label(top, text="", font=("Segoe UI", 14, "bold"), fg=FG, bg=BG)
        self.score_lbl.pack(side="right")

        self.canvas = tk.Label(self, bg="#000", width=VIEW_W, height=VIEW_H)
        self.canvas.pack(padx=12)

        self.story = tk.Label(self, text="", font=("Segoe UI", 13), fg=FG, bg=BG, wraplength=VIEW_W,
                              justify="left", anchor="w")
        self.story.pack(fill="x", padx=12, pady=(8, 2))
        self.feedback = tk.Label(self, text="", font=("Segoe UI", 12), fg=FG, bg=BG, wraplength=VIEW_W,
                                 justify="left", anchor="w")
        self.feedback.pack(fill="x", padx=12)

        self.bar = tk.Frame(self, bg=BG)
        self.bar.pack(fill="x", padx=12, pady=12)

    def _clear_bar(self):
        for w in self.bar.winfo_children():
            w.destroy()

    def _set_image(self, img):
        self._photo = to_photo(img)  # keep a reference or Tk drops it
        self.canvas.configure(image=self._photo, width=VIEW_W, height=VIEW_H)

    # ---------- screens ----------
    def _show_welcome(self):
        self._cancel_timer()
        welcome = np.full((VIEW_H, VIEW_W, 3), (36, 31, 30), np.uint8)
        img, _ = make_image(np.random.default_rng(7), n_coins=9)
        thumb = cv2.resize(img, (VIEW_W - 80, int((VIEW_W - 80) * img.shape[0] / img.shape[1])))
        welcome[40:40 + thumb.shape[0], 40:40 + thumb.shape[1]] = thumb[: VIEW_H - 40]
        self._set_image(welcome)
        self.score_lbl.configure(text="")
        self.story.configure(text="You buy something, pay with a note, and the cashier puts your change on the "
                                  "counter. Count it before the timer runs out, and catch dishonest cashiers. "
                                  "The coin counter plays every round too.")
        self.feedback.configure(text="Points: 100 for the exact amount, up to 50 for speed, 50 for calling the "
                                     f"cashier right. Exchange rates: {self.rates.source}, {self.rates.as_of}.",
                                fg=FG)
        self._clear_bar()
        tk.Label(self.bar, text="Level", fg=FG, bg=BG, font=("Segoe UI", 12)).pack(side="left")
        ttk.Combobox(self.bar, textvariable=self.level, values=list(LEVELS), state="readonly",
                     width=8).pack(side="left", padx=(6, 18))
        tk.Label(self.bar, text="Rounds", fg=FG, bg=BG, font=("Segoe UI", 12)).pack(side="left")
        tk.Spinbox(self.bar, from_=1, to=20, textvariable=self.n_rounds, width=4,
                   font=("Segoe UI", 12)).pack(side="left", padx=(6, 18))
        ttk.Button(self.bar, text="▶  Play", style="Play.TButton", command=self._start).pack(side="right")

    def _start(self):
        self.round_no = 0
        self.you = self.machine = self.machine_right = 0
        self.total_rounds = max(1, int(self.n_rounds.get()))
        self._next_round()

    def _next_round(self):
        if self.round_no >= self.total_rounds:
            return self._show_final()
        self.round_no += 1
        level = self.level.get()
        self.img, gt = make_image(self.rng, n_coins=coins_for_level(level, self.rng))
        self.rnd = make_round(gt["total_egp"], level, self.rng)
        self._update_score()
        self._set_image(self.img)
        self.story.configure(text=f"Round {self.round_no}/{self.total_rounds}:  {self.rnd.story()}")
        self.feedback.configure(text="How much change is on the table? Did you get what you were owed?", fg=FG)

        self._clear_bar()
        tk.Label(self.bar, text="Change (EGP)", fg=FG, bg=BG, font=("Segoe UI", 12)).pack(side="left")
        self.answer.set("")
        entry = tk.Entry(self.bar, textvariable=self.answer, width=8, font=("Segoe UI", 16))
        entry.pack(side="left", padx=8)
        entry.focus_set()
        ttk.Button(self.bar, text="✓ Honest", style="Good.TButton",
                   command=lambda: self._submit(True)).pack(side="left", padx=6)
        ttk.Button(self.bar, text="✗ Short-changed", style="Bad.TButton",
                   command=lambda: self._submit(False)).pack(side="left", padx=6)
        self.timer_lbl = tk.Label(self.bar, text="", font=("Segoe UI", 20, "bold"), fg=ACCENT, bg=BG)
        self.timer_lbl.pack(side="right")
        self.t0 = time.monotonic()
        self._tick()

    def _tick(self):
        left = self.rnd.time_limit_s - (time.monotonic() - self.t0)
        if left <= 0:
            self.timer_lbl.configure(text="0.0 s")
            return self._submit(None, timed_out=True)
        self.timer_lbl.configure(text=f"{left:4.1f} s", fg=BAD if left < 5 else ACCENT)
        self._timer_job = self.after(100, self._tick)

    def _cancel_timer(self):
        if self._timer_job is not None:
            self.after_cancel(self._timer_job)
            self._timer_job = None

    def _submit(self, fair_guess, timed_out=False):
        self._cancel_timer()
        elapsed = time.monotonic() - self.t0
        if timed_out:
            elapsed = self.rnd.time_limit_s + 1e-3
        answer = parse_amount(self.answer.get())
        mine = score_answer(self.rnd, answer, elapsed, fair_guess)
        self.you += mine["points"]

        t1 = time.monotonic()
        reading = self.counter.count(self.img)
        cv_time = time.monotonic() - t1
        cv_total = round(reading.total_egp, 2)
        theirs = score_answer(self.rnd, cv_total, cv_time, abs(cv_total - self.rnd.owed_egp) < 1e-6,
                              speed_bonus=False)
        self.machine += theirs["points"]
        self.machine_right += theirs["correct"]
        self._update_score()
        self._set_image(annotate(self.img, reading))

        on_table = self.rnd.on_table_egp
        money = (f"{on_table:.2f} EGP ({format_money(self.rates.convert(on_table, 'USD'), 'USD')}, "
                 f"{format_money(self.rates.convert(on_table, 'EUR'), 'EUR')})")
        if self.rnd.is_fair:
            verdict = f"The cashier was honest: you were owed {self.rnd.owed_egp:.2f} EGP."
        else:
            verdict = (f"The cashier short-changed you by {self.rnd.short_changed_by:.2f} EGP "
                       f"(you were owed {self.rnd.owed_egp:.2f} EGP).")
        if timed_out:
            head = "Time's up!"
        elif mine["correct"]:
            head = f"Correct in {elapsed:.1f} s!"
        else:
            typed = "nothing" if answer is None else f"{answer:.2f} EGP"
            head = f"Not quite: you typed {typed}."
        self.story.configure(text=f"{head}  On the table: {money}.  {verdict}")
        self.feedback.configure(
            text=f"You +{mine['points']}.  Coin counter read {cv_total:.2f} EGP in {cv_time:.2f} s "
                 f"({'right' if theirs['correct'] else 'wrong'}), +{theirs['points']}.",
            fg=GOOD if mine["points"] >= theirs["points"] else BAD)

        self._clear_bar()
        last = self.round_no >= self.total_rounds
        btn = ttk.Button(self.bar, text="See the result" if last else "Next round  ▶", style="Play.TButton",
                         command=self._next_round)
        btn.pack(side="right")
        btn.focus_set()
        self.bind("<Return>", lambda e: (self.unbind("<Return>"), self._next_round()))

    def _show_final(self):
        if self.you > self.machine:
            msg, col = "You beat the coin counter!", GOOD
        elif self.you < self.machine:
            msg, col = "The coin counter wins this time.", BAD
        else:
            msg, col = "It's a draw.", ACCENT
        screen = np.full((VIEW_H, VIEW_W, 3), (36, 31, 30), np.uint8)
        for i, (text, size) in enumerate([(msg, 1.3), (f"You: {self.you}", 1.1),
                                          (f"Coin counter: {self.machine}", 1.1),
                                          (f"It read {self.machine_right}/{self.total_rounds} totals right", 0.8)]):
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
            cv2.putText(screen, text, ((VIEW_W - tw) // 2, 220 + 80 * i), cv2.FONT_HERSHEY_SIMPLEX, size,
                        (240, 240, 240), 2, cv2.LINE_AA)
        self._set_image(screen)
        self.story.configure(text=msg)
        self.feedback.configure(text=f"Final score: you {self.you}, coin counter {self.machine}.", fg=col)
        self._clear_bar()
        ttk.Button(self.bar, text="Play again", style="Play.TButton", command=self._show_welcome).pack(side="right")

    def _update_score(self):
        self.score_lbl.configure(text=f"You {self.you}   ·   Coin counter {self.machine}")


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    ChangeGame(seed).mainloop()


if __name__ == "__main__":
    main()
