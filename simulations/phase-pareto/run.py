"""Generate the exact deadline-constrained Q-0016 comparisons."""

import csv
from fractions import Fraction
from pathlib import Path


FIELDS = ("h", "static_first", "static_second", "static_end", "min_shared_end",
          "shared_second_at_deadline", "attaining_delay", "static_pareto")
HANDOFF = tuple(map(Fraction, ("0", "1/12", "7/80", "1/11", "1/10", "1/8")))


def main():
    with Path(__file__).with_name("results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for handoff in HANDOFF:
            stage = 5 + handoff
            deadline = 3 * stage
            optimal_end = Fraction(61, 4)
            if deadline < optimal_end:
                second, delay, outcome = "", "", "nondominated"
            else:
                delay = 3 + 3 * handoff
                second = 11 - 9 * handoff
                outcome = "dominated" if second <= 2 * stage else "nondominated"
            writer.writerow((handoff, stage, 2 * stage, deadline, optimal_end, second, delay, outcome))


if __name__ == "__main__":
    main()
