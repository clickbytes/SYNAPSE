"""Check Q-0009 preregistered predictions and report exact case counts."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    results = Path(__file__).with_name("results.csv")
    outcomes = Counter()
    cells = Counter()
    with results.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            pc, pm, dc, dm, h, delta, serial, split, xc, xm, p_time, d_time = map(
                Fraction, row.values()
            )
            assert abs(xc - xm) <= delta
            assert split == max(p_time, d_time)
            assert delta != 0 or split >= serial
            if delta == 1 and h == 0:
                assert split == max(pc + dc, pm + dm)
            if (pc, pm, dc, dm) == (4, 1, 1, 4):
                assert split == max(5 + h, (8 + h) / (1 + delta))
                assert (split < serial) == (h < 3 and delta > h / 8)
                if h == 2 and delta in (Fraction(1, 5), Fraction(2, 5)):
                    assert (split > serial) == (delta == Fraction(1, 5))
            label = "faster" if split < serial else "tied" if split == serial else "slower"
            outcomes[label] += 1
            cells[h, delta, label] += 1
    assert outcomes.total() == 2025
    for label in ("faster", "tied", "slower"):
        print(f"{label}: {outcomes[label]}")
    print("Strict wins out of 81 work pairs per cell")
    print("h/delta  0  1/5  2/5  3/5  1")
    for h in range(5):
        counts = [cells[h, delta, "faster"] for delta in map(Fraction, ("0", "1/5", "2/5", "3/5", "1"))]
        print(f"{h}        " + "    ".join(map(str, counts)))


if __name__ == "__main__":
    main()
