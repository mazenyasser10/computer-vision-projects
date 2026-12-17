"""Count your change: a timed game against the coin counter.

Each round shows a shop counter with your change on it. Count the coins, type the
total, and say whether the cashier was honest, before the timer runs out. The coin
counter reads the same photo, and the scoreboard compares you with it.

Examples:
    python change_game.py                          # 5 rounds, medium, synthetic scenes
    python change_game.py --level hard --rounds 8
    python change_game.py --scenes data/real_composites   # scenes built from real coin photos
    python change_game.py --no-window              # save each round as a JPEG instead of a window
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))

from coin_counter.currency import format_money, get_rates  # noqa: E402
from coin_counter.game import LEVELS, coins_for_level, make_round, parse_amount, score_answer  # noqa: E402
from coin_counter.pipeline import CoinCounter, annotate  # noqa: E402
from make_synthetic import make_image  # noqa: E402


def scene_source(args, rng):
    """Yield (image, ground-truth total) pairs from a folder of scenes or the synthetic generator."""
    if args.scenes:
        pairs = [(p, p.with_suffix(".json")) for p in sorted(Path(args.scenes).glob("*.jpg"))]
        pairs = [(i, j) for i, j in pairs if j.exists()]
        if not pairs:
            sys.exit(f"No .jpg + .json scene pairs in {args.scenes}")
        order = rng.permutation(len(pairs))
        for k in range(args.rounds):
            img_path, gt_path = pairs[order[k % len(pairs)]]
            yield cv2.imread(str(img_path)), json.loads(gt_path.read_text())["total_egp"]
    else:
        for _ in range(args.rounds):
            img, gt = make_image(rng, n_coins=coins_for_level(args.level, rng))
            yield img, gt["total_egp"]


def banner(img, lines):
    out = img.copy()
    scale = img.shape[1] / 1600
    lh = int(40 * scale) + 6
    cv2.rectangle(out, (0, img.shape[0] - lh * len(lines) - 12), (img.shape[1], img.shape[0]), (25, 25, 25), -1)
    for i, line in enumerate(lines):
        y = img.shape[0] - lh * (len(lines) - i) + int(lh * 0.6)
        cv2.putText(out, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class Display:
    def __init__(self, use_window: bool, out_dir: Path):
        self.use_window = use_window
        self.out_dir = out_dir
        if use_window:
            try:
                cv2.namedWindow("Count your change", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Count your change", 1100, 825)
            except cv2.error:
                self.use_window = False
        if not self.use_window:
            out_dir.mkdir(parents=True, exist_ok=True)

    def show(self, img, name):
        if self.use_window:
            cv2.imshow("Count your change", img)
            cv2.waitKey(300)  # let the window paint before the terminal asks for input
        else:
            path = self.out_dir / f"{name}.jpg"
            cv2.imwrite(str(path), img)
            print(f"  (open {path} to see the counter)")

    def close(self):
        if self.use_window:
            cv2.destroyAllWindows()


def ask_yes_no(prompt):
    a = input(prompt).strip().lower()
    return True if a.startswith("y") else False if a.startswith("n") else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--level", choices=list(LEVELS), default="medium")
    ap.add_argument("--scenes", help="folder of .jpg + .json scenes (e.g. from tools/make_real_composites.py)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-window", action="store_true", help="save rounds as JPEGs instead of opening a window")
    ap.add_argument("--out", default="outputs/game")
    ap.add_argument("--offline-rates", action="store_true", help="use built-in exchange rates, no network")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    display = Display(not args.no_window, Path(args.out))
    counter = CoinCounter()
    rates = get_rates(offline=args.offline_rates)
    you = machine = 0
    machine_right = 0

    print(f"\nCOUNT YOUR CHANGE  ({args.level}, {args.rounds} rounds)")
    print("Type the total in EGP (e.g. 7.75 or 775 pt), then say if the cashier was honest.\n")
    for k, (img, true_total) in enumerate(scene_source(args, rng), start=1):
        rnd = make_round(true_total, args.level, rng)
        print(f"Round {k}: {rnd.story()}")
        print(f"  You have {rnd.time_limit_s:.0f} seconds. Go!")
        display.show(banner(img, [f"Round {k}: {rnd.item}, {rnd.price_egp:.2f} EGP, paid {rnd.paid_egp} EGP",
                                  f"Count the change! {rnd.time_limit_s:.0f} s"]), f"round_{k:02d}")

        t0 = time.monotonic()
        answer = parse_amount(input("  Change on the table (EGP): "))
        fair = ask_yes_no("  Did you get the right change? (y/n): ")
        elapsed = time.monotonic() - t0
        result = score_answer(rnd, answer, elapsed, fair)
        you += result["points"]

        t1 = time.monotonic()
        reading = counter.count(img)
        cv_time = time.monotonic() - t1
        cv_round = score_answer(rnd, round(reading.total_egp, 2), cv_time,
                                abs(reading.total_egp - rnd.owed_egp) < 1e-6, speed_bonus=False)
        machine += cv_round["points"]
        machine_right += cv_round["correct"]

        status = "late! " if not result["in_time"] else ""
        print(f"  {status}You took {elapsed:.1f} s. On the table: {rnd.on_table_egp:.2f} EGP "
              f"({format_money(rates.convert(rnd.on_table_egp, 'USD'), 'USD')}, "
              f"{format_money(rates.convert(rnd.on_table_egp, 'EUR'), 'EUR')}).")
        if rnd.is_fair:
            print(f"  The cashier was honest: you were owed {rnd.owed_egp:.2f} EGP.")
        else:
            print(f"  The cashier short-changed you by {rnd.short_changed_by:.2f} EGP "
                  f"(you were owed {rnd.owed_egp:.2f} EGP).")
        print(f"  Coin counter read {reading.total_egp:.2f} EGP in {cv_time:.2f} s"
              f" ({'right' if cv_round['correct'] else 'wrong'}).")
        print(f"  Points: you +{result['points']}, coin counter +{cv_round['points']}.  "
              f"Score: you {you}, coin counter {machine}\n")
        display.show(banner(annotate(img, reading), [f"On the table: {rnd.on_table_egp:.2f} EGP, "
                                                     f"owed {rnd.owed_egp:.2f} EGP",
                                                     f"You {you}  vs  coin counter {machine}"]),
                     f"round_{k:02d}_answer")
        if display.use_window:
            input("  Press Enter for the next round...")

    display.close()
    winner = "You win!" if you > machine else "The coin counter wins." if machine > you else "It's a draw."
    print(f"Final score: you {you}, coin counter {machine}. {winner}")
    print(f"The coin counter got {machine_right}/{args.rounds} totals right. "
          f"Exchange rates: {rates.source}, {rates.as_of}.")


if __name__ == "__main__":
    main()
