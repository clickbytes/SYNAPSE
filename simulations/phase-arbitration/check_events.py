"""Check exclusive resource order schedules and Q13 contention independently."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("g", "h", "s", "contention", "arbitration", "shared", "static", "outcome")


def resource_end(early, late, delay, g):
    remaining = max(F(0), early - delay)
    return delay + remaining + late + g * min(remaining, late) / (1 - g)


def contention(g):
    def bounds(u):
        return (resource_end(F(4), F(1), u, g), resource_end(F(1), F(4), u, g))
    candidates = {F(0), F(1), F(3), F(4)}
    for a, b in zip((F(0), F(1), F(3)), (F(1), F(3), F(4))):
        c0, m0 = bounds(a)
        c1, m1 = bounds(b)
        slope = (c1 - m1 - c0 + m0) / (b - a)
        if slope:
            u = a - (c0 - m0) / slope
            if a <= u <= b:
                candidates.add(u)
    return 8 + min(max(bounds(u)) for u in candidates)


def arbitration(s):
    # P1 resource completions are (4,1). P2 and D1 are both globally
    # eligible at 4. Enumerate P2-first or D1-first on each resource.
    schedules = []
    for compute_p_first, memory_p_first in itertools.product((False, True), repeat=2):
        middle_end, decode_ready = [], []
        for p1, p2, d1, p_first in ((F(4), F(4), F(1), compute_p_first),
                                     (F(1), F(1), F(4), memory_p_first)):
            if p_first:
                end = 4 + p2 + s + d1
                ready = end
            else:
                d1_end = max(F(4), p1 + s) + d1
                end = d1_end + s + p2
                ready = end + s  # P2 -> D2, can start before global release.
            middle_end.append(end)
            decode_ready.append(ready)
        release = max(middle_end)
        schedules.append(max(max(release, decode_ready[0]) + 1,
                             max(release, decode_ready[1]) + 4))
    return min(schedules)


def verify(path):
    grid = set(itertools.product((F(0), F(1, 10), F(1, 4), F(1, 2), F(2, 3), F(3, 4), F(7, 8), F(9, 10)),
                                 (F(0), F(1, 24), F(1, 12), F(1, 8), F(1, 4), F(1, 2)),
                                 (F(0), F(1), F(2), F(17, 8), F(9, 4), F(5, 2), F(4))))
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
            g, h, s, cont, arb, shared, static = values
            key = (g, h, s)
            if key not in grid or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key")
            c, a = contention(g), arbitration(s)
            st = 3 * (5 + h)
            sh = min(c, a)
            outcome = "static-win" if st < sh else ("tie" if st == sh else "shared-win")
            if (cont, arb, shared, static, row["outcome"]) != (c, a, sh, st, outcome):
                raise ValueError(f"line {line}: schedule mismatch for {key}")
            seen.add(key)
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
    print(f"verified {count} cases via four resource-order schedules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
