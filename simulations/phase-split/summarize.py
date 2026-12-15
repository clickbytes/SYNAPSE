"""Check Q-0005 predictions and describe the frozen grid."""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path


def main():
    with Path(__file__).with_name("results.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    earlier = Counter()
    burst, sparse = [], []
    handoff_groups = {}
    for row in rows:
        first = Fraction(row["split_first"])
        completion = Fraction(row["split_end"])
        if completion < Fraction(row["shared_end"]):
            raise SystemExit(f"prediction 1 contradicted: {row}")
        if first < Fraction(row["shared_first"]):
            earlier[(row["workload"], row["spacing"])] += 1
        if row["workload"] == "decode-heavy" and row["fraction"] == "1/2" and row["handoff"] == "0":
            if row["spacing"] == "0":
                burst.append(row)
            if row["spacing"] == "10":
                sparse.append(row)
        key = tuple(row[field] for field in ("workload", "spacing", "fraction", "request"))
        handoff_groups.setdefault(key, []).append((Fraction(row["handoff"]), first, completion))
    first_advance = lambda row: Fraction(row["split_first"]) < Fraction(row["shared_first"])
    if len(burst) != 6 or len(sparse) != 6 or not any(map(first_advance, burst)) or any(map(first_advance, sparse)):
        raise SystemExit("prediction 2 contradicted or control missing")
    for key, group in handoff_groups.items():
        ordered = sorted(group)
        if len(ordered) != 3 or any(
            before[1] != after[1] or before[2] > after[2]
            for before, after in zip(ordered, ordered[1:])
        ):
            raise SystemExit(f"prediction 3 contradicted or handoff row missing: {key}")
    print(f"{len(rows)} paired requests, {sum(earlier.values())} earlier first tokens, 0 earlier completions")
    print(f"Earlier first tokens in designated burst: {sum(map(first_advance, burst))} of 6")
    print(f"Earlier first tokens in designated sparse control: {sum(map(first_advance, sparse))} of 6")
    for key, count in sorted(earlier.items()):
        print(f"{key[0]}, spacing {key[1]}: {count} of 54 paired requests with earlier first token")


if __name__ == "__main__":
    main()
