"""Check Q-0016 boundary predictions and display its exact comparisons."""

import csv
from fractions import Fraction
from pathlib import Path


def main():
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        rows = {Fraction(row["h"]): row for row in csv.DictReader(file)}
    assert len(rows) == 6 and not rows[0]["shared_second_at_deadline"]
    for handoff, row in rows.items():
        if handoff:
            assert row["shared_second_at_deadline"]
        expected = "dominated" if handoff >= Fraction(1, 11) else "nondominated"
        assert row["static_pareto"] == expected
        print(f"h={handoff}: static {row['static_pareto']}, makespan "
              f"{row['static_end']} vs shared optimum {row['min_shared_end']}, "
              f"second first token {row['static_second']} vs "
              f"{row['shared_second_at_deadline'] or 'no feasible shared point'} at static deadline")
    witness = rows[Fraction(7, 80)]
    assert Fraction(witness["static_end"]) > Fraction(witness["min_shared_end"])
    assert Fraction(witness["static_second"]) < Fraction(witness["shared_second_at_deadline"])


if __name__ == "__main__":
    main()
