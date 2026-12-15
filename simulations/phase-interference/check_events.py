"""Verify Q13 with exact piecewise resource-service bounds."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("g", "h", "shared", "delay", "static", "serial", "outcome")


def resource_end(early, late, delay, loss):
    remaining = max(F(0), early - delay)
    if not remaining:
        return delay + late
    # Serve the smaller pending demand first during contention; the other
    # then finishes alone. No service allocation can end contention earlier.
    return delay + remaining + late + loss * min(remaining, late) / (1 - loss)


def middle_bound(delay, loss):
    return max(resource_end(F(4), F(1), delay, loss),
               resource_end(F(1), F(4), delay, loss))


def optimum(loss):
    # Each resource bound is affine between these start-offset breakpoints.
    cuts = [F(0), F(1), F(3), F(4)]
    candidates = set(cuts)
    for left, right in zip(cuts, cuts[1:]):
        c0 = resource_end(F(4), F(1), left, loss)
        c1 = resource_end(F(4), F(1), right, loss)
        m0 = resource_end(F(1), F(4), left, loss)
        m1 = resource_end(F(1), F(4), right, loss)
        intercept = c0 - m0
        slope = (c1 - m1 - intercept) / (right - left)
        if slope:
            crossing = left - intercept / slope
            if left <= crossing <= right:
                candidates.add(crossing)
    return F(8) + min(middle_bound(u, loss) for u in candidates)


def verify(path):
    grid = set(itertools.product((F(0), F(1, 10), F(1, 4), F(1, 2), F(2, 3), F(3, 4), F(7, 8), F(9, 10)),
                                 (F(0), F(1, 24), F(1, 12), F(1, 8), F(1, 4), F(1, 2))))
    seen = set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            values = tuple(F(row[name]) for name in FIELDS[:-1])
            if any(str(value) != row[name] for name, value in zip(FIELDS[:-1], values)):
                raise ValueError(f"line {line}: noncanonical rational")
            g, h, shared, delay, static, serial = values
            if (g, h) not in grid or (g, h) in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key")
            if delay < 0 or F(8) + middle_bound(delay, g) != shared or shared != optimum(g):
                raise ValueError(f"line {line}: shared optimum or witness mismatch")
            # Separate two-stage FIFO schedule for two requests with
            # proportional shares; both durations equal total memory work.
            stage = F(5) + h
            expected_static = 3 * stage
            expected_outcome = "static-win" if static < shared else ("tie" if static == shared else "shared-win")
            if static != expected_static or serial != 16 or row["outcome"] != expected_outcome:
                raise ValueError(f"line {line}: comparator or outcome mismatch")
            seen.add((g, h))
    if seen != grid:
        raise ValueError(f"missing {len(grid - seen)} cases")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases via piecewise resource bounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
