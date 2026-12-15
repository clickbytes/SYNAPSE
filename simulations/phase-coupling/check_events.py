"""Verify constrained continuous allocations by rational polytope vertices."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("p_compute", "p_memory", "d_compute", "d_memory", "h", "delta",
          "serial_interval", "split_interval", "p_compute_share", "p_memory_share", "p_time", "d_time")


def solve_three(equations):
    matrix = [[F(value) for value in row] for row in equations]
    for column in range(3):
        pivot = next((r for r in range(column, 3) if matrix[r][column]), None)
        if pivot is None:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        factor = matrix[column][column]
        matrix[column] = [v / factor for v in matrix[column]]
        for r in range(3):
            if r != column:
                factor = matrix[r][column]
                matrix[r] = [a - factor * b for a, b in zip(matrix[r], matrix[column])]
    return tuple(matrix[i][3] for i in range(3))


def minimum_vertex(pc, pm, dc, dm, h, delta):
    # Variables are cycle C, u = C*x_compute, v = C*x_memory.
    # Each row represents a*C + b*u + c*v >= right-hand side.
    inequalities = [(0, 1, 0, pc), (1, -1, 0, dc), (0, 0, 1, pm),
                    (1, 0, -1, dm + h), (delta, -1, 1, 0), (delta, 1, -1, 0)]
    candidates = []
    for edges in itertools.combinations(inequalities, 3):
        point = solve_three(edges)
        if point is None:
            continue
        if all(a * point[0] + b * point[1] + c * point[2] >= rhs
               for a, b, c, rhs in inequalities):
            candidates.append(point[0])
    if not candidates:
        raise ValueError("no feasible polytope vertex")
    return min(candidates)


def parse_fraction(value):
    try:
        result = F(value)
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ValueError(f"invalid rational {value!r}") from exc
    if str(result) != value:
        raise ValueError(f"noncanonical rational {value!r}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    grid = set(itertools.product(map(F, (1, 2, 4)), map(F, (1, 2, 4)), map(F, (1, 2, 4)),
                                 map(F, (1, 2, 4)), map(F, (0, 1, 2, 3, 4)),
                                 map(F, (0, F(1, 5), F(2, 5), F(3, 5), 1))))
    seen = set()
    try:
        with args.csv.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("unexpected CSV columns")
            for line, row in enumerate(reader, 2):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"line {line}: malformed row")
                values = [parse_fraction(row[name]) for name in FIELDS]
                pc, pm, dc, dm, h, delta, serial, cycle, x, y, pt, dt = values
                key = tuple(values[:6])
                if key not in grid or key in seen:
                    raise ValueError(f"line {line}: unexpected or duplicate key {key}")
                if not (0 < x < 1 and 0 < y < 1 and abs(x - y) <= delta):
                    raise ValueError(f"line {line}: infeasible shares")
                if (serial != max(pc, pm) + max(dc, dm)
                        or pt != max(pc / x, pm / y)
                        or dt != max(dc / (1 - x), (dm + h) / (1 - y))
                        or cycle != max(pt, dt)
                        or cycle != minimum_vertex(pc, pm, dc, dm, h, delta)):
                    raise ValueError(f"line {line}: incorrect duration or optimum for {key}")
                seen.add(key)
        if seen != grid:
            raise ValueError(f"missing {len(grid - seen)} rows")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {len(seen)} rows using exact polytope vertices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
