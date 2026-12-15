"""Generate the Q-0008 equal-budget synthetic comparisons."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ("p_compute", "p_memory", "d_compute", "d_memory", "allocation",
          "p_compute_share", "p_memory_share", "p_time", "d_time", "serial_interval", "split_interval",
          "serial_1", "split_1", "serial_2", "split_2", "serial_8", "split_8")


def rows():
    fractions = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    for pc, pm, dc, dm in product((1, 2, 4), repeat=4):
        fixed = [("fixed", x, y) for x, y in product(fractions, repeat=2)]
        proportional = ("proportional", Fraction(pc, pc + dc), Fraction(pm, pm + dm))
        serial = max(pc, pm) + max(dc, dm)
        for label, x, y in [*fixed, proportional]:
            prefill = max(pc / x, pm / y)
            decode = max(dc / (1 - x), dm / (1 - y))
            interval = max(prefill, decode)
            burst = tuple(value for n in (1, 2, 8)
                          for value in (n * serial, prefill + decode + (n - 1) * interval))
            yield (pc, pm, dc, dm, label, x, y, prefill, decode, serial, interval, *burst)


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
