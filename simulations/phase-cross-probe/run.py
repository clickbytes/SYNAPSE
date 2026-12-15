"""Invert ideal-target probes with bounded rate changes on the other resource."""

import csv
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ("pc", "pm", "dc", "dm", "k", "mode", "p_u", "p_v", "d_u", "d_v",
          "true_outcome", "orthogonal", "bounded")
CAPS = tuple(map(Fraction, ("1", "3/2", "2", "4", "5")))
COUPLING = Fraction(2, 5)


def realizations(cap):
    return (
        ("clean", (1, 1), (1, 1)),
        ("prefill-memory-probe", (1, cap), (1, 1)),
        ("decode-compute-probe", (1, 1), (cap, 1)),
        ("both-subdominant-probes", (1, cap), (cap, 1)),
        ("all-probes", (cap, cap), (cap, cap)),
    )


def observe(compute, memory, factors):
    memory_factor, compute_factor = factors
    return max(4 * compute, memory_factor * memory), max(compute_factor * compute, 4 * memory)


def feasible_segments(base, u, v, cap):
    if min(u, v) < base:
        return []
    upper_compute = min(base, u / 4)
    upper_memory = min(base, v / 4)
    lower_from_u = ((u / 4, 1), (1, u / cap))
    lower_from_v = ((1, v / 4), (v / cap, 1))
    segments = set()
    for (cu, mu), (cv, mv) in product(lower_from_u, lower_from_v):
        compute = max(1, cu, cv)
        memory = max(1, mu, mv)
        if upper_compute == base and compute <= base and memory <= upper_memory:
            segments.add(((base, memory), (base, upper_memory)))
        if upper_memory == base and memory <= base and compute <= upper_compute:
            segments.add(((compute, base), (upper_compute, base)))
    return segments


def consistent_outcome(phase_p, phase_d, cap, cycle):
    p = feasible_segments(*phase_p, cap)
    d = feasible_segments(*phase_d, cap)
    if not p or not d:
        return "inconsistent"
    serial = phase_p[0] + phase_d[0]
    bounds = []
    for (p_low, p_high), (d_low, d_high) in product(p, d):
        bounds.append((cycle(*p_low, *d_low), cycle(*p_high, *d_high)))
    if max(high for _, high in bounds) < serial:
        return "gain"
    if min(low for low, _ in bounds) >= serial:
        return "no-gain"
    return "unresolved"


def main():
    allocate = runpy.run_path(str(ROOT.parent / "phase-coupling" / "run.py"))["constrained_allocation"]

    def cycle(pc, pm, dc, dm):
        return allocate(pc, pm, dc, dm + 2, COUPLING)[0]

    with (ROOT / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for pc, pm, dc, dm in product(map(Fraction, (1, 2, 4)), repeat=4):
            p_base, d_base = max(pc, pm), max(dc, dm)
            actual = "gain" if cycle(pc, pm, dc, dm) < p_base + d_base else "no-gain"
            for cap in CAPS:
                for label, p_factors, d_factors in realizations(cap):
                    p_times = observe(pc, pm, p_factors)
                    d_times = observe(dc, dm, d_factors)
                    p, d = (p_base, *p_times), (d_base, *d_times)
                    orthogonal = consistent_outcome(p, d, Fraction(1), cycle)
                    bounded = consistent_outcome(p, d, cap, cycle)
                    writer.writerow((pc, pm, dc, dm, cap, label, *p_times, *d_times, actual, orthogonal, bounded))


if __name__ == "__main__":
    main()
