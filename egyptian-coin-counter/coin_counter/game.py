"""Rules of the "count your change" game, kept separate from the terminal UI so they can be tested.

Each round is a small shop scene: you buy something, pay with a banknote, and the
cashier puts your change on the counter. You have a few seconds to count it. The
cashier is sometimes dishonest, so the change on the table is not always what you
are owed. The coin counter plays the same round and its reading is shown next to yours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Prices are only for flavour; they are picked so the change fits the coins on the table.
ITEMS = (
    "a plate of koshary",
    "two ta'meya sandwiches",
    "a metro ticket",
    "a cup of sugarcane juice",
    "a bag of lib (roasted seeds)",
    "a bottle of water",
    "a hawawshi",
    "a newspaper",
    "a pack of tissues",
    "a cup of tea at the ahwa",
)
BANKNOTES = (5, 10, 20, 50, 100, 200)

LEVELS = {
    # name: (min coins, max coins, seconds allowed)
    "easy": (3, 6, 20.0),
    "medium": (6, 10, 25.0),
    "hard": (10, 15, 30.0),
}

SHORT_CHANGE_STEPS = (0.25, 0.50, 1.00)


@dataclass
class Round:
    item: str
    price_egp: float
    paid_egp: int
    owed_egp: float  # what the cashier should give back
    on_table_egp: float  # what the coins actually add up to
    time_limit_s: float

    @property
    def short_changed_by(self) -> float:
        return round(self.owed_egp - self.on_table_egp, 2)

    @property
    def is_fair(self) -> bool:
        return abs(self.short_changed_by) < 1e-6

    def story(self) -> str:
        return (f"You buy {self.item} for {self.price_egp:.2f} EGP and pay with a {self.paid_egp} EGP note. "
                f"The cashier puts your change on the counter.")


def coins_for_level(level: str, rng: np.random.Generator) -> int:
    lo, hi, _ = LEVELS[level]
    return int(rng.integers(lo, hi + 1))


def make_round(on_table_egp: float, level: str, rng: np.random.Generator, cheat_prob: float = 0.35) -> Round:
    """Build the shop story around coins whose total is already known."""
    on_table = round(on_table_egp, 2)
    cheat = rng.random() < cheat_prob
    short = float(rng.choice(SHORT_CHANGE_STEPS)) if cheat else 0.0
    owed = round(on_table + short, 2)
    # Smallest banknote that leaves a believable price (at least 1 EGP).
    paid = next((n for n in BANKNOTES if n - owed >= 1.0), int(math.ceil(owed + 1)))
    if rng.random() < 0.3:  # sometimes pay with a bigger note than needed
        bigger = [n for n in BANKNOTES if n > paid]
        if bigger:
            paid = bigger[0]
    price = round(paid - owed, 2)
    return Round(
        item=str(rng.choice(ITEMS)),
        price_egp=price,
        paid_egp=paid,
        owed_egp=owed,
        on_table_egp=on_table,
        time_limit_s=LEVELS[level][2],
    )


def parse_amount(text: str) -> float | None:
    """Accept '7.5', '7,50', '7.50 EGP' or '750 pt'."""
    t = text.strip().lower().replace(",", ".")
    piastres = t.endswith("pt") or t.endswith("piastres")
    for suffix in ("egp", "le", "piastres", "pt", "£", "e£"):
        t = t.removesuffix(suffix).strip()
    try:
        value = float(t)
    except ValueError:
        return None
    return round(value / 100 if piastres else value, 2)


def score_answer(rnd: Round, answer_egp: float | None, elapsed_s: float, fair_guess: bool | None = None,
                 speed_bonus: bool = True) -> dict:
    """Points for one round.

    * 100 points for the exact amount on the table, within the time limit, plus up to
      50 bonus points for speed (the coin counter plays without the speed bonus,
      since it always answers in well under a second).
    * 50 extra points for correctly calling out a dishonest cashier (or trusting an honest one).
    * Late or wrong answers score 0 for the count.
    """
    in_time = elapsed_s <= rnd.time_limit_s
    correct = answer_egp is not None and abs(answer_egp - rnd.on_table_egp) < 1e-6
    points = 0
    if correct and in_time:
        points += 100
        if speed_bonus:
            points += int(round(50 * (1 - elapsed_s / rnd.time_limit_s)))
    fair_right = fair_guess is not None and fair_guess == rnd.is_fair
    if fair_right and in_time:
        points += 50
    return {"correct": correct, "in_time": in_time, "fair_call_right": fair_right, "points": points}
