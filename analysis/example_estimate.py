#!/usr/bin/env python3
"""Worked example of an analysis: a Monte Carlo estimate of pi. Standard library only.

    python analysis/example_estimate.py            print the table
    python analysis/example_estimate.py --write    write analysis/results/example.csv

It shows the shape every analysis here has: an explicit seed, a table written
by the script and never typed, and a test that regenerates the table and
compares it with the saved one (tests/test_example.py). Remove it with the
rest of the worked example: `python init.py` does that when a project is named.
"""

import os
import random
import sys

SEED = 20261203
DRAWS = [1000, 10000, 100000]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "example.csv")


def estimate(draws, seed=SEED):
    """The share of points of the unit square that fall inside the quarter circle, times four."""
    rng = random.Random(seed)
    inside = sum(1 for _ in range(draws) if rng.random() ** 2 + rng.random() ** 2 <= 1.0)
    return 4.0 * inside / draws


def table():
    lines = ["seed,draws,estimate"]
    lines += ["%d,%d,%.5f" % (SEED, n, estimate(n)) for n in DRAWS]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if "--write" in sys.argv:
        with open(OUT, "w", encoding="utf-8", newline="\n") as f:
            f.write(table())
        print("wrote %s" % os.path.relpath(OUT))
    else:
        sys.stdout.write(table())
