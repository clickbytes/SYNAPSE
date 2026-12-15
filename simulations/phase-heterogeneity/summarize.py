"""Check Q-0018 interval inequalities, order controls and mean-vector witnesses."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    rows = {}
    counts = Counter()
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            pattern, allocation, xc, xm, periods, actual, mean, serial, actual_end, mean_end = row.values()
            key = pattern, allocation, Fraction(xc), Fraction(xm), int(periods)
            values = tuple(map(Fraction, (actual, mean, serial, actual_end, mean_end)))
            rows[key] = values
            assert values[0] >= values[1]
            counts["mean interval too low"] += values[0] > values[1]
            counts["mean burst too low"] += values[3] > values[4]
            counts["mean burst too high"] += values[3] < values[4]
    assert len(rows) == 480
    for (pattern, *settings), values in rows.items():
        reverse = rows[(pattern[::-1], *settings)]
        assert reverse[:3] == values[:3]
        assert reverse[4] == values[4]
    half = Fraction(1, 2)
    for periods in (1, 2, 8):
        cd = rows["CD", "fixed", half, half, periods]
        dc = rows["DC", "fixed", half, half, periods]
        assert cd[0] == dc[0] == 5
        assert cd[3] == 10 * periods + 2 and dc[3] == 10 * periods + 8
        ab = rows["AB", "fixed", half, half, periods]
        assert ab[:3] == (8, 7, 8)
        ab_prop = rows["AB", "mean-proportional", Fraction(7, 12), Fraction(5, 12), periods]
        assert ab_prop[1] == 6 and ab_prop[0] > ab_prop[2] == 8
    print("verified 480 cases")
    for label, amount in counts.items():
        print(f"{label}: {amount}")


if __name__ == "__main__":
    main()
