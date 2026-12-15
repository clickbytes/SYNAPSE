"""Verify Q19 inverse classifications using direct feasible face endpoints."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("pc", "pm", "dc", "dm", "k", "mode", "p_u", "p_v", "d_u", "d_v",
          "true_outcome", "orthogonal", "bounded")
MODES = ("clean", "prefill-memory-probe", "decode-compute-probe", "both-subdominant-probes", "all-probes")


def observations(c, m, b, a):
    return max(4*c, b*m), max(a*c, 4*m)


def feasible_endpoints(base, u, v, k):
    # Each exact-base face fixes one coordinate. Feasibility can change only
    # at boundaries of max(4c,m) <= U <= max(4c,k*m), and its V analogue.
    candidates = {F(1), base, base / 4, base / k, 4*base, k*base}
    for observed in (u, v):
        candidates.update((observed, observed / 4, observed / k))
    points = set()
    for z in candidates:
        for c, m in ((base, z), (z, base)):
            if (1 <= c <= 4 and 1 <= m <= 4 and max(c, m) == base
                    and max(4*c, m) <= u <= max(4*c, k*m)
                    and max(c, 4*m) <= v <= max(k*c, 4*m)):
                points.add((c, m))
    return points


def cycle(pc, pm, dc, dm):
    return max(pc + dc, pm + dm + 2, (pc + dm + 2) / F(7, 5), (pm + dc) / F(7, 5))


def classify(pb, db, pu, pv, du, dv, bound):
    ps, ds = feasible_endpoints(pb, pu, pv, bound), feasible_endpoints(db, du, dv, bound)
    if not ps or not ds:
        return "inconsistent"
    outcomes = [cycle(pc, pm, dc, dm) for (pc, pm), (dc, dm) in itertools.product(ps, ds)]
    serial = pb + db
    return "gain" if max(outcomes) < serial else ("no-gain" if min(outcomes) >= serial else "unresolved")


def verify(path):
    grid = set(itertools.product(*([(F(1), F(2), F(4))] * 4), (F(1), F(3, 2), F(2), F(4), F(5)), MODES))
    seen = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            names = ("pc", "pm", "dc", "dm", "k", "p_u", "p_v", "d_u", "d_v")
            vals = tuple(F(row[name]) for name in names)
            if any(str(value) != row[name] for name, value in zip(names, vals)):
                raise ValueError(f"line {line}: noncanonical rational")
            pc, pm, dc, dm, k, pu, pv, du, dv = vals
            mode = row["mode"]
            key = (pc, pm, dc, dm, k, mode)
            if key not in grid or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key")
            p_b = k if mode == "all-probes" else F(1)
            p_a = k if mode in ("prefill-memory-probe", "both-subdominant-probes", "all-probes") else F(1)
            d_b = k if mode in ("decode-compute-probe", "both-subdominant-probes", "all-probes") else F(1)
            d_a = k if mode == "all-probes" else F(1)
            if (pu, pv) != observations(pc, pm, p_b, p_a) or (du, dv) != observations(dc, dm, d_b, d_a):
                raise ValueError(f"line {line}: probe observations differ")
            pb, db = max(pc, pm), max(dc, dm)
            true = "gain" if cycle(pc, pm, dc, dm) < pb + db else "no-gain"
            orthogonal = classify(pb, db, pu, pv, du, dv, F(1))
            bounded = classify(pb, db, pu, pv, du, dv, k)
            if (row["true_outcome"], row["orthogonal"], row["bounded"]) != (true, orthogonal, bounded):
                raise ValueError(f"line {line}: classification mismatch for {key}")
            if bounded in ("gain", "no-gain") and bounded != true:
                raise ValueError(f"line {line}: false bounded certificate")
            if orthogonal == "gain" and true != "gain":
                raise ValueError(f"line {line}: false orthogonal gain")
            if k < 4 and ((pu > pv) - (pu < pv) != (pc > pm) - (pc < pm)
                          or (du > dv) - (du < dv) != (dc > dm) - (dc < dm)):
                raise ValueError(f"line {line}: probe sign mismatch")
            seen[key] = (true, orthogonal, bounded)
    if set(seen) != grid:
        raise ValueError(f"missing {len(grid - set(seen))} cases")
    witness = (F(4), F(1), F(1), F(4), F(2), "prefill-memory-probe")
    if seen[witness] != ("gain", "no-gain", "unresolved"):
        raise ValueError("false non-gain witness mismatch")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases by direct max-breakpoint inversion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
