"""Generate the preregistered Q-0005 synthetic grid using exact event times."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


WORKLOADS = {
    "balanced": ((1, 1),) * 6,
    "decode-heavy": ((1, 4),) * 6,
    "prefill-heavy": ((4, 1),) * 6,
    "alternating": ((1, 4), (4, 1)) * 3,
}
FIELDS = ("workload", "spacing", "fraction", "handoff", "request",
          "shared_first", "shared_end", "split_first", "split_end")


def event_rows():
    allocations = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    handoffs = (Fraction(0), Fraction(1, 2), Fraction(2))
    for (name, workload), spacing, fraction, handoff in product(
        WORKLOADS.items(), (0, 1, 3, 10), allocations, handoffs
    ):
        shared_end = split_first = split_end = Fraction(0)
        for request, (prefill, decode) in enumerate(workload, 1):
            arrival = (request - 1) * spacing
            shared_first = max(arrival, shared_end) + prefill
            shared_end = shared_first + decode
            split_first = max(arrival, split_first) + prefill / fraction
            split_end = max(split_first, split_end) + (decode + handoff) / (1 - fraction)
            yield (name, spacing, fraction, handoff, request,
                   shared_first, shared_end, split_first, split_end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(event_rows())


if __name__ == "__main__":
    main()
