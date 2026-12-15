"""Generate fixed-share periodic work comparisons using FIFO events."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


FIELDS = ("pattern", "allocation", "xc", "xm", "periods", "actual_interval", "mean_interval",
          "serial_interval", "actual_end", "mean_end")
TYPES = {
    "A": ((4, 1), (1, 4)),
    "B": ((3, 4), (4, 3)),
    "C": ((1, 1), (4, 4)),
    "D": ((4, 4), (1, 1)),
}


def mean(first, second):
    return Fraction(first + second, 2)


def phase_duration(work, rates):
    return max(demand / rate for demand, rate in zip(work, rates))


def burst(stage_times, periods):
    prefilled = finished = 0
    for prefill, decode in stage_times * periods:
        prefilled += prefill
        finished = max(prefilled, finished) + decode
    return finished


def main():
    fixed = [("fixed", xc, xm) for xc, xm in product(map(Fraction, ("1/4", "1/2", "3/4")), repeat=2)]
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for first, second in product(TYPES, repeat=2):
            work = (TYPES[first], TYPES[second])
            (pc, pm), (dc, dm) = tuple(
                tuple(mean(left, right) for left, right in zip(*phase_work))
                for phase_work in zip(*work)
            )
            prop = ("mean-proportional", pc / (pc + dc), pm / (pm + dm))
            serial = mean(*(max(prefill) + max(decode) for prefill, decode in work))
            for (allocation, xc, xm), periods in product([*fixed, prop], (1, 2, 8)):
                rates_p, rates_d = (xc, xm), (1 - xc, 1 - xm)
                stage_times = tuple(
                    (phase_duration(prefill, rates_p), phase_duration(decode, rates_d))
                    for prefill, decode in work
                )
                mean_times = (phase_duration((pc, pm), rates_p), phase_duration((dc, dm), rates_d))
                actual_interval = max(mean(*times) for times in zip(*stage_times))
                writer.writerow((first + second, allocation, xc, xm, periods, actual_interval,
                                 max(mean_times), serial, burst(stage_times, periods),
                                 burst((mean_times, mean_times), periods)))


if __name__ == "__main__":
    main()
