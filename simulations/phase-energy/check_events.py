"""Verify Q17 by resource-work and ownership-transition accounting."""

import argparse
import csv
import itertools
import runpy
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("s", "h", "e", "r", "contention_time", "arbitration_time", "static_time",
          "contention_energy", "arbitration_energy", "static_energy", "shared_time", "shared_energy",
          "time_outcome", "energy_outcome")


def outcome(static, shared):
    return "static-win" if static < shared else ("tie" if static == shared else "shared-win")


def verify(path):
    checker = runpy.run_path(str(Path(__file__).resolve().parent.parent / "phase-arbitration" / "check_events.py"))
    contention_time = checker["contention"](F(3, 4))
    grid = set(itertools.product((F(0), F(1), F(2), F(9, 4), F(4)),
                                 (F(0), F(1, 24), F(1, 12), F(1, 8)),
                                 (F(0), F(1, 8), F(1, 2), F(1)),
                                 (F(0), F(1, 128), F(1, 32), F(1, 8))))
    seen = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            values = tuple(F(row[name]) for name in FIELDS[:-2])
            if any(str(value) != row[name] for name, value in zip(FIELDS[:-2], values)):
                raise ValueError(f"line {line}: noncanonical rational")
            s, h, e, r, ct, at, st, ce, ae, se, shared_t, shared_e = values
            key = (s, h, e, r)
            if key not in grid or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key")
            a_time = checker["arbitration"](s)
            # Two P and two D phases each use compute+memory = 5 units.
            base_work = 2 * (4 + 1 + 1 + 4)
            s_time = 3 * (5 + h)
            c_energy = base_work + contention_time
            # P2-first on each resource needs one P->D ownership change.
            a_energy = base_work + a_time + 2 * e
            s_energy = base_work + 2*h + (1+r)*s_time
            expected = (contention_time, a_time, s_time, c_energy, a_energy, s_energy,
                        min(contention_time, a_time), min(c_energy, a_energy))
            if values[4:] != expected or row["time_outcome"] != outcome(s_time, expected[6]) or row["energy_outcome"] != outcome(s_energy, expected[7]):
                raise ValueError(f"line {line}: accounting mismatch for {key}")
            seen[key] = (row["time_outcome"], row["energy_outcome"])
    if set(seen) != grid:
        raise ValueError(f"missing {len(grid - set(seen))} cases")
    if seen[(F(4), F(0), F(0), F(1, 32))] != ("static-win", "shared-win"):
        raise ValueError("first reversal missing")
    if seen[(F(1), F(0), F(1), F(0))] != ("shared-win", "static-win"):
        raise ValueError("second reversal missing")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases by independent energy accounting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
