"""Generate exact timing signatures and throughput targets for Q-0010."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


FIELDS = (
    "pc", "pm", "dc", "dm", "p_base", "d_base", "p_c2", "p_m2", "d_c2",
    "d_m2", "p_c4", "p_m4", "d_c4", "d_m4", "serial", "ideal", "constrained",
)


def probes(compute, memory, slowdown):
    return max(slowdown * compute, memory), max(compute, slowdown * memory)


def main():
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for pc, pm, dc, dm in product((1, 2, 4), repeat=4):
            p_base, d_base = max(pc, pm), max(dc, dm)
            dm_transfer = dm + 2
            coupling = Fraction(7, 5)
            constrained = max(
                pc + dc, pm + dm_transfer, (pc + dm_transfer) / coupling, (pm + dc) / coupling
            )
            writer.writerow(
                (pc, pm, dc, dm, p_base, d_base,
                 *probes(pc, pm, 2), *probes(dc, dm, 2),
                 *probes(pc, pm, 4), *probes(dc, dm, 4),
                 p_base + d_base, max(pc + dc, pm + dm), constrained)
            )


if __name__ == "__main__":
    main()
