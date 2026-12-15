"""Verify Q16 deadline-constrained points by piecewise resource replay."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("h", "static_first", "static_second", "static_end", "min_shared_end",
          "shared_second_at_deadline", "attaining_delay", "static_pareto")
LOSS = F(3, 4)


def resource_times(p_work, d_work, delay, early, priority):
    # One resource independently serves the first admitted head alone until
    # the second arrives, then serves one chosen head first under loss.
    first = p_work if early == "p" else d_work
    second = d_work if early == "p" else p_work
    remaining = max(F(0), first - delay)
    if not remaining:
        first_end, second_end = first, delay + second
    else:
        first_is_prior = priority == early
        if first_is_prior:
            first_end = delay + remaining / (1 - LOSS)
            second_end = first_end + second
        else:
            second_end = delay + second / (1 - LOSS)
            first_end = second_end + remaining
    return (first_end, second_end) if early == "p" else (second_end, first_end)


def evaluate(delay, early, cp, mp):
    pc, dc = resource_times(F(4), F(1), delay, early, cp)
    pm, dm = resource_times(F(1), F(4), delay, early, mp)
    p_end, d_end = max(pc, pm), max(dc, dm)
    return F(4) + p_end, F(8) + max(p_end, d_end)


def candidates(deadline):
    # Per-resource endpoint functions are affine on [0,1] and [1,4].
    # Add intersections between any endpoint functions and with the deadline.
    for early, cp, mp in itertools.product(("p", "d"), repeat=3):
        for left, right in ((F(0), F(1)), (F(1), F(4))):
            def lines(u):
                pc, dc = resource_times(F(4), F(1), u, early, cp)
                pm, dm = resource_times(F(1), F(4), u, early, mp)
                return (pc, pm, dc, dm, deadline - 8)
            l, r = lines(left), lines(right)
            offsets = {left, right}
            for i, j in itertools.combinations(range(5), 2):
                start = l[i] - l[j]
                slope = (r[i] - r[j] - start) / (right - left)
                if slope:
                    u = left - start / slope
                    if left <= u <= right:
                        offsets.add(u)
            for u in offsets:
                yield u, early, cp, mp, *evaluate(u, early, cp, mp)


def verify(path):
    grid = {F(0), F(1, 12), F(7, 80), F(1, 11), F(1, 10), F(1, 8)}
    seen = set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            names = FIELDS[:5]
            vals = [F(row[name]) for name in names]
            if any(str(value) != row[name] for name, value in zip(names, vals)):
                raise ValueError(f"line {line}: noncanonical rational")
            h, first, second, deadline, min_end = vals
            if h not in grid or h in seen:
                raise ValueError(f"line {line}: unexpected or duplicate h")
            if (first, second, deadline) != (5 + h, 10 + 2*h, 15 + 3*h):
                raise ValueError(f"line {line}: static vector mismatch")
            points = list(candidates(deadline))
            if min_end != min(point[-1] for point in points):
                raise ValueError(f"line {line}: minimum shared makespan mismatch")
            eligible = [point for point in points if point[-1] <= deadline]
            if not eligible:
                if row["shared_second_at_deadline"] or row["attaining_delay"]:
                    raise ValueError(f"line {line}: unexpected deadline witness")
                label = "nondominated"
            else:
                best = min(point[-2] for point in eligible)
                observed = F(row["shared_second_at_deadline"])
                delay = F(row["attaining_delay"])
                if (str(observed) != row["shared_second_at_deadline"] or str(delay) != row["attaining_delay"]
                        or observed != best or not any(evaluate(delay, early, cp, mp) == (best, end)
                        for early, cp, mp in itertools.product(("p", "d"), repeat=3)
                        for end in (evaluate(delay, early, cp, mp)[1],) if end <= deadline)):
                    raise ValueError(f"line {line}: deadline optimum or witness mismatch")
                label = "dominated" if best <= second else "nondominated"
            if row["static_pareto"] != label:
                raise ValueError(f"line {line}: dominance mismatch")
            seen.add(h)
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
    print(f"verified {count} cases via piecewise priority replay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
