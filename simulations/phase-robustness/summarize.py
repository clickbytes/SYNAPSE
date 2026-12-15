"""Verify Q-0011 decision soundness and summarize the sensitivity grid."""

import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


def main():
    cells = defaultdict(Counter)
    sweeps = defaultdict(list)
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            values = tuple(Fraction(value) for field, value in row.items() if field != "outcome")
            pc, pm, dc, dm, factor, width, serial, lower, upper = values
            actual = max(pc + dc, pm + dm + 2, (pc + dm + 2) * 5 / 7, (pm + dc) * 5 / 7)
            assert lower <= actual <= upper
            outcome = row["outcome"]
            if outcome == "gain":
                assert actual < serial
            if outcome == "no-gain":
                assert actual >= serial
            cells[factor, width][outcome] += 1
            sweeps[pc, pm, dc, dm, factor].append((width, lower, upper, outcome))
    assert sum(cell.total() for cell in cells.values()) == 972
    for sweep in sweeps.values():
        for (_, low, high, label), (_, wider_low, wider_high, wider_label) in zip(sweep, sweep[1:]):
            assert wider_low <= low <= high <= wider_high
            assert wider_label in (label, "unresolved")
    assert cells[4, 0]["unresolved"] == 0
    witness = {(factor, w): label for factor in (2, 4) for w, _, _, label in sweeps[4, 1, 1, 4, factor]}
    assert witness[2, 0] == "unresolved"
    assert witness[4, 1] == "gain"
    assert witness[4, 4] == "unresolved"
    print("r,e | gain no-gain unresolved")
    for (factor, width), counts in sorted(cells.items()):
        print(f"{factor},{width} | {counts['gain']} {counts['no-gain']} {counts['unresolved']}")


if __name__ == "__main__":
    main()
