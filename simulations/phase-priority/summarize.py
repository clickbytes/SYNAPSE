"""Verify the frozen phase-aware comparisons and print their outcomes."""

import csv
from collections import Counter
from fractions import Fraction

from run import ROOT, WORKLOADS


def main():
    counts = Counter()
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            name, spacing, request = row["workload"], int(row["spacing"]), int(row["request"])
            share, quantum, ideal, shared, split, shared_end, split_end = (
                Fraction(row[field]) for field in
                ("fraction", "quantum", "ideal_first", "shared_first", "split_first", "shared_end", "split_end")
            )
            prefill, _ = WORKLOADS[name][request - 1]
            eligible = quantum <= prefill * (1 / share - 1)
            if not ideal <= shared <= ideal + quantum:
                raise SystemExit(f"prediction 1 delay bound contradicted: {row}")
            if (eligible or spacing == 0) and split < shared:
                raise SystemExit(f"prediction 1 or 2 contradicted: {row}")
            if name == "prefill-heavy" and spacing == 0 and share == Fraction(1, 2) and request == 1:
                counts["completion_control"] += 1
                if split_end >= shared_end:
                    raise SystemExit(f"prediction 3 contradicted: {row}")
            if name == "decode-heavy" and spacing == 3 and share == Fraction(1, 2) and quantum == 4:
                counts["outside_control"] += 1
                counts["outside_earlier"] += split < shared
            counts["requests"] += 1
            counts["sufficient_bound"] += eligible
            counts["earlier_split_first"] += split < shared
            counts["earlier_split_completion"] += split_end < shared_end
    if counts["requests"] != 1440 or counts["completion_control"] != 5 or counts["outside_control"] != 6:
        raise SystemExit("missing required comparisons")
    if not counts["outside_earlier"]:
        raise SystemExit("prediction 4 contradicted")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
