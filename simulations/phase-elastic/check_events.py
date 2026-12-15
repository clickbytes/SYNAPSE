"""Verify Q12 using independent exact resource-completion event replay."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("pc", "pm", "dc", "dm", "allocation", "xc", "xm", "n", "elastic_first",
          "elastic_finish", "elastic_end", "static_first", "static_finish", "static_end", "serial_end")


def elastic_trace(pc, pm, dc, dm, x, y, n):
    now = F(0)
    p_count = d_count = 0
    p = [pc, pm]
    d = None
    p_done, d_done = [], []
    while d_count < n:
        rates_p, rates_d = [F(0), F(0)], [F(0), F(0)]
        for i, fraction in enumerate((x, y)):
            needs_p = p is not None and p[i] > 0
            needs_d = d is not None and d[i] > 0
            if needs_p and needs_d:
                rates_p[i], rates_d[i] = fraction, 1 - fraction
            elif needs_p:
                rates_p[i] = F(1)
            elif needs_d:
                rates_d[i] = F(1)
        deadlines = [p[i] / rates_p[i] for i in range(2) if rates_p[i]] if p is not None else []
        if d is not None:
            deadlines += [d[i] / rates_d[i] for i in range(2) if rates_d[i]]
        if not deadlines:
            raise ValueError("deadlocked schedule")
        duration = min(deadlines)
        now += duration
        if p is not None:
            p = [p[i] - rates_p[i] * duration for i in range(2)]
        if d is not None:
            d = [d[i] - rates_d[i] * duration for i in range(2)]
        if d is not None and d == [0, 0]:
            d_done.append(now)
            d_count += 1
            d = None
        if p is not None and p == [0, 0]:
            p_done.append(now)
            p_count += 1
            p = [pc, pm] if p_count < n else None
        if d is None and d_count < p_count:
            d = [dc, dm]
    return p_done, d_done


def static_trace(pc, pm, dc, dm, x, y, n):
    pt, dt = max(pc / x, pm / y), max(dc / (1-x), dm / (1-y))
    pre, end = F(0), F(0)
    ps, ds = [], []
    for _ in range(n):
        pre += pt
        end = max(pre, end) + dt
        ps.append(pre)
        ds.append(end)
    return ps, ds


def grid():
    for pc, pm, dc, dm in itertools.product((F(1), F(2), F(4)), repeat=4):
        fixed = (("fixed", x, y) for x, y in itertools.product((F(1, 4), F(1, 2), F(3, 4)), repeat=2))
        proportional = [("proportional", pc / (pc + dc), pm / (pm + dm))]
        for label, x, y in itertools.chain(fixed, proportional):
            for n in (1, 2, 8):
                yield pc, pm, dc, dm, label, x, y, n


def verify(path):
    expected, seen = set(grid()), set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            values = {name: F(row[name]) for name in FIELDS if name != "allocation"}
            if any(str(value) != row[name] for name, value in values.items()):
                raise ValueError(f"line {line}: noncanonical rational")
            pc, pm, dc, dm, x, y = (values[name] for name in ("pc", "pm", "dc", "dm", "xc", "xm"))
            n = values["n"]
            key = (pc, pm, dc, dm, row["allocation"], x, y, n)
            if key not in expected or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key {key}")
            ep, ed = elastic_trace(pc, pm, dc, dm, x, y, int(n))
            sp, sd = static_trace(pc, pm, dc, dm, x, y, int(n))
            computed = (ep[0], ed[0], ed[-1], sp[0], sd[0], sd[-1], n * (max(pc, pm) + max(dc, dm)))
            if tuple(values[name] for name in FIELDS[8:]) != computed:
                raise ValueError(f"line {line}: event mismatch for {key}")
            if any(a > b for a, b in zip(ep + ed, sp + sd)):
                raise ValueError(f"line {line}: elastic phase later than static for {key}")
            if ed[-1] < n * max(pc + dc, pm + dm):
                raise ValueError(f"line {line}: resource work lower bound violated")
            seen.add(key)
    if seen != expected:
        raise ValueError(f"missing {len(expected - seen)} cases")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases via resource-completion event replay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
