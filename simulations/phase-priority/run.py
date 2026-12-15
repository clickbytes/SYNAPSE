"""Generate Q-0006 exact schedules and match the registered Q-0005 split."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKLOADS = {
    "balanced": ((1, 1),) * 6,
    "decode-heavy": ((1, 4),) * 6,
    "prefill-heavy": ((4, 1),) * 6,
    "alternating": ((1, 4), (4, 1)) * 3,
}
FIELDS = ("workload", "spacing", "fraction", "quantum", "request", "ideal_first",
          "shared_first", "shared_end", "split_first", "split_end")


def schedule(work, spacing, quantum, overhead=0):
    remaining = [Fraction(decode) for _, decode in work]
    ready_index = decode_index = 0
    clock = Fraction(0)
    first, end, ideal = [], [], []
    for index, (prefill, _) in enumerate(work):
        earliest = max(index * spacing, ideal[-1] if ideal else 0)
        ideal.append(earliest + prefill)
    while decode_index < len(work):
        if ready_index < len(work) and ready_index * spacing <= clock:
            clock += work[ready_index][0]
            first.append(clock)
            ready_index += 1
        elif decode_index < ready_index:
            done = min(quantum, remaining[decode_index])
            clock += overhead + done
            remaining[decode_index] -= done
            if remaining[decode_index] == 0:
                end.append(clock)
                decode_index += 1
        else:
            clock = Fraction(ready_index * spacing)
    return zip(ideal, first, end)


def split_events():
    with (ROOT.parent / "phase-split" / "results.csv").open(newline="", encoding="utf-8") as source:
        return {
            (row["workload"], int(row["spacing"]), Fraction(row["fraction"]), int(row["request"])):
                (Fraction(row["split_first"]), Fraction(row["split_end"]))
            for row in csv.DictReader(source) if row["handoff"] == "0"
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv")
    args = parser.parse_args()
    split = split_events()
    allocations = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    quanta = (Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for (name, work), spacing, quantum in product(WORKLOADS.items(), (0, 1, 3, 10), quanta):
            events = list(schedule(work, spacing, quantum))
            for fraction, (request, timings) in product(allocations, enumerate(events, 1)):
                writer.writerow((name, spacing, fraction, quantum, request, *timings,
                                 *split[name, spacing, fraction, request]))


if __name__ == "__main__":
    main()
