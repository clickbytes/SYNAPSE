"""Generate the exact Q-0014 comparison against two shared controls."""

import csv
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ("g", "h", "s", "contention", "arbitration", "shared", "static", "outcome")
SWITCH_COSTS = tuple(map(Fraction, ("0", "1", "2", "17/8", "9/4", "5/2", "4")))


def main():
    parameters = runpy.run_path(str(ROOT.parent / "phase-interference" / "run.py"))
    with (ROOT / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for loss, handoff, switch in product(parameters["LOSSES"], parameters["HANDOFF"], SWITCH_COSTS):
            contention = 13 + min(loss / (1 - loss), 3 * loss)
            arbitration = 13 + switch
            shared = min(contention, arbitration)
            static = 15 + 3 * handoff
            outcome = "static-win" if static < shared else "tie" if static == shared else "shared-win"
            writer.writerow((loss, handoff, switch, contention, arbitration, shared, static, outcome))


if __name__ == "__main__":
    main()
