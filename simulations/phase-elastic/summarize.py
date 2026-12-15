"""Check Q-0012 dominance, capacity limits and the frozen witnesses."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    comparisons = Counter()
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            values = [Fraction(value) for field, value in row.items() if field != "allocation"]
            pc, pm, dc, dm, xc, xm, count, first, finish, end, static_first, static_finish, static_end, serial = values
            assert first <= static_first and finish <= static_finish and end <= static_end
            limit = max(pc + dc, pm + dm)
            assert count * limit <= end
            if count == 1:
                assert end == serial < static_end
            if row["allocation"] == "proportional":
                assert static_end == (count + 1) * limit
                if (pc, pm, dc, dm) == (4, 1, 1, 4) and count == 2:
                    assert (end, static_end, serial) == (13, 15, 16)
                if (pc, pm, dc, dm) == (4, 1, 4, 2):
                    assert end == serial < static_end
            comparisons["cases"] += 1
            comparisons["earlier first completion"] += finish < static_finish
            comparisons["earlier final makespan"] += end < static_end
            comparisons["strict improvement over serial"] += end < serial
            comparisons["strict loss to serial"] += end > serial
    assert comparisons["cases"] == 2430
    for label, amount in comparisons.items():
        print(f"{label}: {amount}")


if __name__ == "__main__":
    main()
