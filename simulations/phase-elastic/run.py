"""Replay the Q-0012 elastic scheduler in exact rational event time."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


FIELDS = ("pc", "pm", "dc", "dm", "allocation", "xc", "xm", "n", "elastic_first",
          "elastic_finish", "elastic_end", "static_first", "static_finish", "static_end", "serial_end")


def elastic_events(prefill, decode, shares, count):
    remaining = [list(prefill), [0, 0]]
    reservations = [shares, tuple(1 - rate for rate in shares)]
    prefilled = completed = 0
    clock = Fraction(0)
    first_events, final_events = [], []
    while completed < count:
        rates = [
            [
                0 if work == 0 else reservations[stage][resource] if remaining[1 - stage][resource] else 1
                for resource, work in enumerate(active_work)
            ]
            for stage, active_work in enumerate(remaining)
        ]
        step = min(remaining[s][r] / rate for s, phase in enumerate(rates) for r, rate in enumerate(phase) if rate)
        clock += step
        was_decoding = completed < prefilled
        for stage, active_rates in enumerate(rates):
            for resource, rate in enumerate(active_rates):
                remaining[stage][resource] -= step * rate
        if prefilled < count and not any(remaining[0]):
            prefilled += 1
            first_events.append(clock)
            if prefilled < count:
                remaining[0] = list(prefill)
        if was_decoding and not any(remaining[1]):
            completed += 1
            final_events.append(clock)
        if completed < prefilled and not any(remaining[1]):
            remaining[1] = list(decode)
    return first_events, final_events


def main():
    workloads = product(map(Fraction, (1, 2, 4)), repeat=4)
    fixed = [("fixed", xc, xm) for xc, xm in product(map(Fraction, ("1/4", "1/2", "3/4")), repeat=2)]
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for pc, pm, dc, dm in workloads:
            allocations = [*fixed, ("proportional", pc / (pc + dc), pm / (pm + dm))]
            for (allocation, xc, xm), count in product(allocations, (1, 2, 8)):
                first, final = elastic_events((pc, pm), (dc, dm), (xc, xm), count)
                stage_p = max(pc / xc, pm / xm)
                stage_d = max(dc / (1 - xc), dm / (1 - xm))
                static_first = stage_p
                static_finish = stage_p + stage_d
                interval = max(stage_p, stage_d)
                static_end = static_finish + (count - 1) * interval
                serial_end = count * (max(pc, pm) + max(dc, dm))
                assert all(event <= request * stage_p for request, event in enumerate(first, 1))
                assert all(event <= static_finish + index * interval for index, event in enumerate(final))
                writer.writerow((pc, pm, dc, dm, allocation, xc, xm, count, first[0], final[0], final[-1],
                                 static_first, static_finish, static_end, serial_end))


if __name__ == "__main__":
    main()
