"""Check Q-0014 crossover predictions and report the matched outcomes."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    outcomes = Counter()
    witnesses = {}
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            loss, handoff, switch, contention, arbitration, shared, static = (
                Fraction(value) for field, value in row.items() if field != "outcome"
            )
            assert arbitration == 13 + switch
            assert shared == min(contention, arbitration) <= 16
            assert (static < shared) == (loss > Fraction(2, 3) + handoff and switch > 2 + 3 * handoff)
            outcomes[row["outcome"]] += 1
            outcomes["prior wins"] += static < contention
            if loss == Fraction(3, 4) and handoff == Fraction(1, 24):
                assert static < contention
                witnesses[switch] = row["outcome"]
    assert witnesses[2] == "shared-win"
    assert witnesses[Fraction(17, 8)] == "tie"
    assert witnesses[Fraction(9, 4)] == "static-win"
    assert outcomes["static-win"] + outcomes["tie"] + outcomes["shared-win"] == 336
    for label in ("static-win", "tie", "shared-win", "prior wins"):
        print(f"{label}: {outcomes[label]}")


if __name__ == "__main__":
    main()
