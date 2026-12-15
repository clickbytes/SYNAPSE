"""Verify Q10 rows and observational groups by pairwise inverse comparison."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("pc", "pm", "dc", "dm", "p_base", "d_base", "p_c2", "p_m2", "d_c2", "d_m2",
          "p_c4", "p_m4", "d_c4", "d_m4", "serial", "ideal", "constrained")


def probe(c, m, factor):
    return max(c, m), max(factor * c, m), max(c, factor * m)


def verify(path):
    all_work = set(itertools.product((F(1), F(2), F(4)), repeat=4))
    seen = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            values = tuple(F(row[name]) for name in FIELDS)
            if any(str(value) != row[name] for name, value in zip(FIELDS, values)):
                raise ValueError(f"line {line}: noncanonical rational")
            pc, pm, dc, dm = values[:4]
            key = values[:4]
            if key not in all_work or key in seen:
                raise ValueError(f"line {line}: unexpected or repeated workload")
            pb, p2c, p2m = probe(pc, pm, 2)
            db, d2c, d2m = probe(dc, dm, 2)
            _, p4c, p4m = probe(pc, pm, 4)
            _, d4c, d4m = probe(dc, dm, 4)
            serial = pb + db
            independent = max(pc + dc, pm + dm)
            # Feasibility requires lower/upper intervals for both resource shares
            # and mutual distance <= delta; each bound supplies a lower cycle.
            constrained = max(pc + dc, pm + dm + 2,
                              (pc + dm + 2) / F(7, 5), (pm + dc) / F(7, 5))
            expected = (pb, db, p2c, p2m, d2c, d2m, p4c, p4m, d4c, d4m,
                        serial, independent, constrained)
            if values[4:] != expected:
                raise ValueError(f"line {line}: inconsistent timing or outcome")
            seen[key] = expected
    if set(seen) != all_work:
        raise ValueError(f"missing {len(all_work - set(seen))} workloads")

    # Pairwise comparison gives inverse group equivalence without group building.
    for (work_a, a), (work_b, b) in itertools.combinations(seen.items(), 2):
        if a[:2] == b[:2] and ((a[11] < a[10]) != (b[11] < b[10])):
            base_ambiguous = True
            break
    else:
        base_ambiguous = False
    if not base_ambiguous:
        raise ValueError("expected base timing ambiguity absent")
    constrained_ambiguous = False
    for (work_a, a), (work_b, b) in itertools.combinations(seen.items(), 2):
        same2 = a[:6] == b[:6]
        same4 = a[:10] == b[:10]
        if same2 and ((a[11] < a[10]) != (b[11] < b[10])):
            raise ValueError("r=2 strict gain differs within a signature")
        if same2 and ((a[12] < a[10]) != (b[12] < b[10])):
            constrained_ambiguous = True
        if same4 and work_a != work_b:
            raise ValueError("r=4 signatures are not unique")
    if not constrained_ambiguous:
        raise ValueError("expected constrained r=2 ambiguity absent")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} workloads and pairwise signature distinctions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
