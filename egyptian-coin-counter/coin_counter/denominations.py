"""Egyptian coin specifications used for radius-based binning.

Diameters come from the Egyptian pound article on Wikipedia (current series,
checked 2026-12). The colour class of each coin is used only by the stretch-goal
colour check; verify both values against your own coins with calipers/photos
before trusting the output, because Egypt has re-issued several coins since
2021 and announced a new 1 and 2 pound coin in 2026.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Denomination:
    name: str
    value_egp: float
    diameter_mm: float
    # "silver", "gold" or "bimetal" (centre and ring different colours)
    color: str


# GUESS: colour classes are from memory of the 2007-2008 series, please verify.
EGYPTIAN_COINS = (
    Denomination("10 PT", 0.10, 19.0, "silver"),
    Denomination("25 PT", 0.25, 21.0, "silver"),
    Denomination("50 PT", 0.50, 23.0, "gold"),
    Denomination("1 EGP", 1.00, 25.0, "bimetal"),
)


def by_name(name: str) -> Denomination:
    for d in EGYPTIAN_COINS:
        if d.name == name:
            return d
    raise KeyError(name)
