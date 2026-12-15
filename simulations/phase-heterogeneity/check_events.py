"""Verify Q18 FIFO bursts with an independent prefix-suffix expression."""

import argparse
import csv
import itertools
from fractions import Fraction as F
from pathlib import Path

FIELDS = ("pattern", "allocation", "xc", "xm", "periods", "actual_interval", "mean_interval",
          "serial_interval", "actual_end", "mean_end")
WORK = {"A": ((4, 1), (1, 4)), "B": ((3, 4), (4, 3)),
        "C": ((1, 1), (4, 4)), "D": ((4, 4), (1, 1))}


def stage(work, shares):
    return max(F(work[0]) / shares[0], F(work[1]) / shares[1])


def end_time(prefills, decodes):
    return max(sum(prefills[:i+1], F(0)) + sum(decodes[i:], F(0)) for i in range(len(prefills)))


def expected_rows():
    rows = {}
    for pair in itertools.product(WORK, repeat=2):
        work = [WORK[name] for name in pair]
        means = [tuple(F(work[0][phase][i] + work[1][phase][i], 2) for i in range(2)) for phase in range(2)]
        fixed = (("fixed", x, y) for x, y in itertools.product((F(1, 4), F(1, 2), F(3, 4)), repeat=2))
        proportional = [("mean-proportional", means[0][0] / (means[0][0] + means[1][0]),
                         means[0][1] / (means[0][1] + means[1][1]))]
        for label, x, y in itertools.chain(fixed, proportional):
            p = [stage(item[0], (x, y)) for item in work]
            d = [stage(item[1], (1-x, 1-y)) for item in work]
            mp, md = stage(means[0], (x, y)), stage(means[1], (1-x, 1-y))
            actual_interval, mean_interval = max(sum(p)/2, sum(d)/2), max(mp, md)
            serial = sum(max(pw) + max(dw) for pw, dw in work) / F(2)
            for periods in (1, 2, 8):
                key = ("".join(pair), label, str(x), str(y), str(periods))
                rows[key] = tuple(map(str, (actual_interval, mean_interval, serial,
                                             end_time(p * periods, d * periods),
                                             end_time([mp] * (2 * periods), [md] * (2 * periods)))))
    return rows


def verify(path):
    expected, seen = expected_rows(), set()
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected CSV columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"line {line}: malformed row")
            key = tuple(row[name] for name in FIELDS[:5])
            if key not in expected or key in seen:
                raise ValueError(f"line {line}: unexpected or duplicate key {key}")
            if tuple(row[name] for name in FIELDS[5:]) != expected[key]:
                raise ValueError(f"line {line}: mismatched outcome for {key}")
            seen.add(key)
    if seen != set(expected):
        raise ValueError(f"missing {len(set(expected) - seen)} cases")
    for key, values in expected.items():
        pattern, label, x, y, periods = key
        reverse = (pattern[::-1], label, x, y, periods)
        if reverse in expected and values[0] != expected[reverse][0]:
            raise ValueError("order-dependent asymptotic interval")
        if F(values[1]) > F(values[0]):
            raise ValueError("mean-vector exceeds actual interval")
    for periods in (1, 2, 8):
        for pattern, offset in (("CD", 2), ("DC", 8)):
            key = (pattern, "fixed", "1/2", "1/2", str(periods))
            if F(expected[key][3]) != 10*periods + offset:
                raise ValueError("CD/DC witness mismatch")
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        count = verify(args.csv)
    except (OSError, ValueError, ZeroDivisionError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {count} cases by FIFO prefix-suffix maxima")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
