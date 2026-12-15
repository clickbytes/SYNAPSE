"""Verify Q-0019 inference and the false, well-fitted rejection witness."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    counts = Counter()
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            pc, pm, dc, dm, cap, pu, pv, du, dv = (
                Fraction(row[field]) for field in ("pc", "pm", "dc", "dm", "k", "p_u", "p_v", "d_u", "d_v")
            )
            actual, ideal, bounded = row["true_outcome"], row["orthogonal"], row["bounded"]
            assert bounded == actual or bounded == "unresolved"
            assert ideal != "gain" or actual == "gain"
            if cap < 4:
                for c, m, u, v in ((pc, pm, pu, pv), (dc, dm, du, dv)):
                    assert (c < m, c == m) == (u < v, u == v)
            if max(pu, pv) > 4 * max(pc, pm) or max(du, dv) > 4 * max(dc, dm):
                assert ideal == "inconsistent"
            if (pc, pm, dc, dm, cap, row["mode"]) == (4, 1, 1, 4, 2, "prefill-memory-probe"):
                assert (actual, ideal, bounded) == ("gain", "no-gain", "unresolved")
            counts["cases"] += 1
            counts["orthogonal false no-gain"] += (actual, ideal) == ("gain", "no-gain")
            counts[f"orthogonal {ideal}"] += 1
            counts[f"bounded {bounded}"] += 1
    assert counts["cases"] == 2025
    assert counts["orthogonal false no-gain"] > 0
    for label, amount in sorted(counts.items()):
        print(f"{label}: {amount}")


if __name__ == "__main__":
    main()
