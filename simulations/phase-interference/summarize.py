"""Check Q-0013 sensitivity boundaries and report outcomes."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    outcomes = Counter()
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            loss, handoff, shared, delay, static, serial = (Fraction(value) for value in list(row.values())[:-1])
            assert 0 <= delay <= 4 and shared <= serial
            assert (static < shared) == (loss > Fraction(2, 3) + handoff)
            assert (static == shared) == (loss == Fraction(2, 3) + handoff)
            if loss == 0:
                assert shared == 13
            if loss == Fraction(3, 4):
                if handoff == 0:
                    assert static < shared
                if handoff == Fraction(1, 12):
                    assert static == shared
                if handoff == Fraction(1, 8):
                    assert static > shared
            outcomes[row["outcome"]] += 1
    assert outcomes.total() == 48
    for label in ("static-win", "tie", "shared-win"):
        print(f"{label}: {outcomes[label]}")


if __name__ == "__main__":
    main()
