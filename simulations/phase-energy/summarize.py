"""Check Q-0017 reversal predictions."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    counts = Counter()
    witnesses = {}
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            switch, handoff, switch_energy, reservation = (Fraction(row[field]) for field in ("s", "h", "e", "r"))
            timings = row["time_outcome"], row["energy_outcome"]
            counts[timings] += 1
            if switch_energy == 0:
                assert timings[1] != "static-win" or timings[0] == "static-win"
                if handoff == reservation == 0:
                    assert timings[0] == timings[1]
            witnesses[switch, handoff, switch_energy, reservation] = timings
    assert counts.total() == 320
    assert witnesses[4, 0, 0, Fraction(1, 32)] == ("static-win", "shared-win")
    assert witnesses[1, 0, 1, 0] == ("shared-win", "static-win")
    for (time_outcome, energy_outcome), count in sorted(counts.items()):
        print(f"{time_outcome} time, {energy_outcome} energy: {count}")


if __name__ == "__main__":
    main()
