"""Generate the Q-0007 fixed decode-overhead schedules."""

import argparse
import csv
import math
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ("workload", "spacing", "fraction", "quantum", "overhead", "request", "ideal_first",
          "shared_first", "shared_end", "split_first", "split_end", "fragments")


def split_schedule(work, spacing, share):
    prefill_end = decode_end = Fraction(0)
    for index, (prefill, decode) in enumerate(work):
        prefill_end = max(prefill_end, index * spacing) + prefill / share
        decode_end = max(decode_end, prefill_end) + decode / (1 - share)
        yield prefill_end, decode_end


def rows():
    phase = runpy.run_path(str(ROOT.parent / "phase-priority" / "run.py"))
    spacings = (Fraction(0), Fraction(1), Fraction(3), Fraction(7, 2), Fraction(10))
    shares = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    quanta = (Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))
    overheads = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1))
    settings = list(product(phase["WORKLOADS"].items(), spacings, shares, quanta, overheads))
    settings.extend((("boundary-witness", ((1, 4), (1, 4))), Fraction(7, 2), Fraction(1, 2),
                     Fraction(2), overhead) for overhead in (Fraction(0), Fraction(1)))
    for (name, work), spacing, share, quantum, overhead in settings:
        shared = phase["schedule"](work, spacing, quantum, overhead=overhead)
        split = split_schedule(work, spacing, share)
        fragments = sum(math.ceil(decode / quantum) for _, decode in work)
        for request, (shared_times, split_times) in enumerate(zip(shared, split, strict=True), 1):
            yield (name, spacing, share, quantum, overhead, request, *shared_times, *split_times, fragments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv")
    args = parser.parse_args()
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows())


if __name__ == "__main__":
    main()
