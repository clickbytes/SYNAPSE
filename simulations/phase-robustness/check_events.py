"""Independently verify interval extrema using feasible face breakpoints."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("pc", "pm", "dc", "dm", "r", "e", "serial", "lower", "upper", "outcome")


def face_endpoints(c, m, r, error):
    base = max(c, m)
    obs_c, obs_m = max(r*c, m), max(c, r*m)
    # Along each exact-base face only one coordinate varies. Its feasibility
    # can change at the bounds or at the breakpoints of either max probe.
    candidates = {F(1), base, base / r}
    for observation in (obs_c, obs_m):
        for boundary in (observation - error, observation + error):
            candidates.add(boundary)
            candidates.add(boundary / r)
    points = set()
    for variable in candidates:
        for a, b in ((base, variable), (variable, base)):
            if (1 <= a <= 4 and 1 <= b <= 4 and max(a, b) == base
                    and abs(max(r*a, b) - obs_c) <= error
                    and abs(max(a, r*b) - obs_m) <= error):
                points.add((a, b))
    if not points:
        raise ValueError("no feasible endpoint")
    return points


def cycle(pc, pm, dc, dm):
    return max(pc + dc, pm + dm + 2, (pc + dm + 2) / F(7, 5), (pm + dc) / F(7, 5))


def verify(path):
    grid = set(itertools.product(*([(F(1), F(2), F(4))] * 4), (F(2), F(4)),
                                 (F(0), F(1, 4), F(1, 2), F(1), F(2), F(4))))
    seen = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            vals = tuple(F(row[name]) for name in FIELDS[:-1])
            if any(str(v) != row[name] for name, v in zip(FIELDS[:-1], vals)):
                raise ValueError(f"line {line}: noncanonical rational")
            pc, pm, dc, dm, r, e, serial, lower, upper = vals
            key = vals[:6]
            if key not in grid or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key")
            p_points = face_endpoints(pc, pm, r, e)
            d_points = face_endpoints(dc, dm, r, e)
            candidates = [cycle(a, b, c, d) for (a, b), (c, d) in itertools.product(p_points, d_points)]
            # The maximum of monotone affine terms is monotone on each face;
            # its minimum and maximum occur at that face's feasible endpoints.
            expected_lower, expected_upper = min(candidates), max(candidates)
            expected_serial = max(pc, pm) + max(dc, dm)
            outcome = "gain" if expected_upper < expected_serial else (
                "no-gain" if expected_lower >= expected_serial else "unresolved")
            if (serial, lower, upper, row["outcome"]) != (expected_serial, expected_lower, expected_upper, outcome):
                raise ValueError(f"line {line}: incorrect extrema or outcome for {key}")
            seen[key] = outcome
    if set(seen) != grid:
        raise ValueError(f"missing {len(grid - set(seen))} cases")
    for pc, pm, dc, dm, r in itertools.product(*([(F(1), F(2), F(4))] * 4), (F(2), F(4))):
        outcomes = [seen[(pc, pm, dc, dm, r, e)] for e in (F(0), F(1, 4), F(1, 2), F(1), F(2), F(4))]
        if any(outcomes[i] == "unresolved" and outcomes[i + 1] != "unresolved" for i in range(5)):
            raise ValueError("uncertainty widening made an unresolved case decisive")
        if r == 4 and outcomes[0] == "unresolved":
            raise ValueError("exact r=4 observation unexpectedly unresolved")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases using feasible face breakpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
