"""Independently verify the frozen two-resource grid and FIFO burst schedules."""

import argparse
import csv
import itertools
from fractions import Fraction
from pathlib import Path

FIELDS = ("p_compute", "p_memory", "d_compute", "d_memory", "allocation",
          "p_compute_share", "p_memory_share", "p_time", "d_time", "serial_interval",
          "split_interval", "serial_1", "split_1", "serial_2", "split_2", "serial_8", "split_8")


def fifo_burst(n, p_time, d_time):
    """Schedule each prefill and decode completion in FIFO order."""
    prefill_end = decode_end = Fraction(0)
    for _ in range(n):
        prefill_end += p_time
        decode_end = max(prefill_end, decode_end) + d_time
    return decode_end


def expected_rows():
    rows = {}
    for pc, pm, dc, dm in itertools.product((1, 2, 4), repeat=4):
        fixed = (("fixed", x, y) for x, y in itertools.product(
            (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)), repeat=2))
        prop = [("proportional", Fraction(pc, pc + dc), Fraction(pm, pm + dm))]
        for label, x, y in itertools.chain(fixed, prop):
            p_time = max(Fraction(pc) / x, Fraction(pm) / y)
            d_time = max(Fraction(dc) / (1 - x), Fraction(dm) / (1 - y))
            serial = max(pc, pm) + max(dc, dm)
            split = max(p_time, d_time)
            key = tuple(map(str, (pc, pm, dc, dm, label, x, y)))
            values = [p_time, d_time, serial, split]
            for n in (1, 2, 8):
                values.extend((n * serial, fifo_burst(n, p_time, d_time)))
            rows[key] = tuple(map(str, values))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        expected, seen = expected_rows(), set()
        with args.csv.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("unexpected CSV columns")
            for line, row in enumerate(reader, 2):
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"line {line}: malformed row")
                key = tuple(row[name] for name in FIELDS[:7])
                if key not in expected or key in seen:
                    raise ValueError(f"line {line}: unexpected or duplicate key {key}")
                actual = tuple(row[name] for name in FIELDS[7:])
                if actual != expected[key]:
                    raise ValueError(f"line {line}: {key}: got {actual}, expected {expected[key]}")
                seen.add(key)
        if len(seen) != len(expected):
            raise ValueError(f"missing {len(expected) - len(seen)} rows")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {len(seen)} rows using independent FIFO event recurrence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
