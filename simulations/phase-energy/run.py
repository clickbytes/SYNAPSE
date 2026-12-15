"""Evaluate normalized service energy and time on the same-work grid."""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path


FIELDS = ("s", "h", "e", "r", "contention_time", "arbitration_time", "static_time",
          "contention_energy", "arbitration_energy", "static_energy", "shared_time",
          "shared_energy", "time_outcome", "energy_outcome")
SWITCH_TIMES = tuple(map(Fraction, ("0", "1", "2", "9/4", "4")))
HANDOFF = tuple(map(Fraction, ("0", "1/24", "1/12", "1/8")))
SWITCH_ENERGIES = tuple(map(Fraction, ("0", "1/8", "1/2", "1")))
RESERVATION_POWER = tuple(map(Fraction, ("0", "1/128", "1/32", "1/8")))


def outcome(static, shared):
    return "static-win" if static < shared else "tie" if static == shared else "shared-win"


def main():
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        grid = product(SWITCH_TIMES, HANDOFF, SWITCH_ENERGIES, RESERVATION_POWER)
        for switch_time, handoff, switch_energy, reservation in grid:
            contention_time = Fraction(61, 4)
            arbitration_time = 13 + switch_time
            static_time = 15 + 3 * handoff
            base_work = 2 * (4 + 1 + 1 + 4)
            contention_energy = base_work + contention_time
            arbitration_energy = base_work + arbitration_time + 2 * switch_energy
            static_energy = base_work + (1 + reservation) * static_time + 2 * handoff
            shared_time = min(contention_time, arbitration_time)
            shared_energy = min(contention_energy, arbitration_energy)
            writer.writerow(
                (switch_time, handoff, switch_energy, reservation, contention_time, arbitration_time, static_time,
                 contention_energy, arbitration_energy, static_energy, shared_time, shared_energy,
                 outcome(static_time, shared_time), outcome(static_energy, shared_energy))
            )


if __name__ == "__main__":
    main()
