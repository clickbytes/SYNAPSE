"""Generate the frozen constrained allocation cases using exact arithmetic."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


FIELDS = (
    "p_compute", "p_memory", "d_compute", "d_memory", "h", "delta",
    "serial_interval", "split_interval", "p_compute_share", "p_memory_share",
    "p_time", "d_time",
)


def constrained_allocation(prefill_compute, prefill_memory, decode_compute, decode_memory, delta):
    interval = max(
        prefill_compute + decode_compute,
        prefill_memory + decode_memory,
        (prefill_compute + decode_memory) / (1 + delta),
        (prefill_memory + decode_compute) / (1 + delta),
    )
    compute_min = prefill_compute / interval
    memory_min = prefill_memory / interval
    # Raise the smaller lower endpoint only as far as the share constraint requires.
    compute_share = max(compute_min, memory_min - delta)
    memory_share = max(memory_min, compute_min - delta)
    prefill_time = max(prefill_compute / compute_share, prefill_memory / memory_share)
    decode_time = max(decode_compute / (1 - compute_share), decode_memory / (1 - memory_share))
    return interval, compute_share, memory_share, prefill_time, decode_time


def main():
    workloads = product(map(Fraction, (1, 2, 4)), repeat=4)
    differences = tuple(Fraction(value) for value in ("0", "1/5", "2/5", "3/5", "1"))
    directory = Path(__file__).parent
    with (directory / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for pc, pm, dc, dm in workloads:
            serial = max(pc, pm) + max(dc, dm)
            for h, delta in product(range(5), differences):
                result = constrained_allocation(pc, pm, dc, dm + h, delta)
                writer.writerow((pc, pm, dc, dm, h, delta, serial, *result))


if __name__ == "__main__":
    main()
