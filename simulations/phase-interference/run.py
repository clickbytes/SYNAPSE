"""Evaluate the frozen two-request contention witness in exact time."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


LOSSES = tuple(map(Fraction, ("0", "1/10", "1/4", "1/2", "2/3", "3/4", "7/8", "9/10")))
HANDOFF = tuple(map(Fraction, ("0", "1/24", "1/12", "1/8", "1/4", "1/2")))
FIELDS = ("g", "h", "shared", "delay", "static", "serial", "outcome")


def main():
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for loss, handoff in product(LOSSES, HANDOFF):
            shared = 13 + min(loss / (1 - loss), 3 * loss)
            delay = 0 if loss <= Fraction(2, 3) else 1 + 3 * loss
            static = 15 + 3 * handoff
            label = "static-win" if static < shared else "tie" if static == shared else "shared-win"
            writer.writerow((loss, handoff, shared, delay, static, 16, label))


if __name__ == "__main__":
    main()
