"""Verify Q-0007 predictions, including the zero-overhead regression."""

import csv
import runpy
from collections import Counter
from fractions import Fraction

from run import ROOT


def main():
    phase = ROOT.parent / "phase-priority"
    workloads = runpy.run_path(str(phase / "run.py"))["WORKLOADS"]
    with (phase / "results.csv").open(newline="", encoding="utf-8") as source:
        prior = {
            tuple(row[key] for key in ("workload", "spacing", "fraction", "quantum", "request")):
                tuple(row[key] for key in ("ideal_first", "shared_first", "shared_end", "split_first", "split_end"))
            for row in csv.DictReader(source)
        }
    counts = Counter()
    witness = {}
    with (ROOT / "results.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            name, spacing, request = row["workload"], Fraction(row["spacing"]), int(row["request"])
            x, q, h, ideal, shared, complete, split = (
                Fraction(row[key]) for key in
                ("fraction", "quantum", "overhead", "ideal_first", "shared_first", "shared_end", "split_first")
            )
            work = ((1, 4), (1, 4)) if name == "boundary-witness" else workloads[name]
            prefill, _ = work[request - 1]
            sufficient = q + h <= prefill * (1 / x - 1)
            if not ideal <= shared <= ideal + q + h or (sufficient and split < shared):
                raise SystemExit(f"prediction 1 contradicted: {row}")
            if spacing == 0:
                makespan = sum(p + d for p, d in work) + h * int(row["fragments"])
                if shared != sum(p for p, _ in work[:request]) or (request == len(work) and complete != makespan):
                    raise SystemExit(f"prediction 2 contradicted: {row}")
            if name == "boundary-witness" and request == 2:
                witness[h] = (shared, complete)
            key = tuple(row[key] for key in ("workload", "spacing", "fraction", "quantum", "request"))
            if h == 0 and key in prior:
                times = tuple(row[key] for key in ("ideal_first", "shared_first", "shared_end", "split_first", "split_end"))
                if times != prior[key]:
                    raise SystemExit(f"prediction 4 contradicted: {row}")
                counts["matching_zero_overhead"] += 1
            counts["requests"] += 1
            counts["sufficient_bound"] += sufficient
    before, after = witness.get(0), witness.get(1)
    if before is None or after is None or not (after[0] < before[0] and after[1] > before[1]):
        raise SystemExit(f"prediction 3 contradicted: {witness}")
    if counts["requests"] != 5764 or counts["matching_zero_overhead"] != 1152:
        raise SystemExit(f"missing frozen cases: {counts}")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    print(f"witness second first-token time {before[0]} -> {after[0]}, final completion {before[1]} -> {after[1]}")


if __name__ == "__main__":
    main()
