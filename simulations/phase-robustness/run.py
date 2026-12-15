"""Invert bounded ideal probe timings over a continuous demand domain."""

import csv
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ("pc", "pm", "dc", "dm", "r", "e", "serial", "lower", "upper", "outcome")
WIDTHS = tuple(map(Fraction, ("0", "1/4", "1/2", "1", "2", "4")))


def feasible_faces(c, m, factor, width, probe):
    base = max(c, m)
    centers = probe(c, m, factor)
    bounds = []
    for center in centers:
        low_probe, high_probe = center - width, center + width
        low_demand = max(Fraction(1), low_probe / factor) if low_probe > base else Fraction(1)
        high_demand = min(base, high_probe / factor)
        bounds.append((low_demand, high_demand))
    for fixed, free in ((0, 1), (1, 0)):
        if bounds[fixed][0] <= base <= bounds[fixed][1] and bounds[free][0] <= bounds[free][1]:
            yield tuple((base, base) if index == fixed else bounds[free] for index in range(2))


def interval_bounds(prefill, decode, allocate):
    endpoints = []
    for prefill_face, decode_face in product(prefill, decode):
        bounds = prefill_face + decode_face
        lower_pc, lower_pm, lower_dc, lower_dm = (bound[0] for bound in bounds)
        upper_pc, upper_pm, upper_dc, upper_dm = (bound[1] for bound in bounds)
        coupling = Fraction(2, 5)
        lo = allocate(lower_pc, lower_pm, lower_dc, lower_dm + 2, coupling)[0]
        hi = allocate(upper_pc, upper_pm, upper_dc, upper_dm + 2, coupling)[0]
        endpoints.append((lo, hi))
    return min(lo for lo, _ in endpoints), max(hi for _, hi in endpoints)


def main():
    allocate = runpy.run_path(str(ROOT.parent / "phase-coupling" / "run.py"))["constrained_allocation"]
    probe = runpy.run_path(str(ROOT.parent / "phase-identification" / "run.py"))["probes"]
    with (ROOT / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for pc, pm, dc, dm in product(map(Fraction, (1, 2, 4)), repeat=4):
            serial = max(pc, pm) + max(dc, dm)
            for factor, width in product((2, 4), WIDTHS):
                prefill = feasible_faces(pc, pm, factor, width, probe)
                decode = feasible_faces(dc, dm, factor, width, probe)
                lower, upper = interval_bounds(prefill, decode, allocate)
                outcome = "gain" if upper < serial else "no-gain" if lower >= serial else "unresolved"
                writer.writerow((pc, pm, dc, dm, factor, width, serial, lower, upper, outcome))


if __name__ == "__main__":
    main()
