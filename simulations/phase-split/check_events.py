"""Independently check the frozen phase-split grid using integer tick steps."""

import argparse
import csv
import itertools
from collections import deque
from fractions import Fraction
from pathlib import Path


TICKS = 12
FIELDS = ("workload", "spacing", "fraction", "handoff", "request",
          "shared_first", "shared_end", "split_first", "split_end")
WORKLOADS = {"balanced": [(1, 1)] * 6, "decode-heavy": [(1, 4)] * 6,
             "prefill-heavy": [(4, 1)] * 6, "alternating": [(1, 4), (4, 1)] * 3}


def trace(work, spacing, share, handoff):
    """Step discrete ticks; finish events precede arrivals and dispatch."""
    shared_q, pre_q, dec_q = deque(), deque(), deque()
    shared, pre, dec = None, None, None
    sf, se, pf, pe = ([None] * 6 for _ in range(4))
    tick = 0
    while any(value is None for value in pe) or any(value is None for value in se):
        if shared and shared[1] == tick:
            i, _, stage = shared
            if stage == "prefill":
                sf[i] = tick
                shared = (i, tick + work[i][1] * TICKS, "decode")
            else:
                se[i] = tick
                shared = None
        if pre and pre[1] == tick:
            i, _ = pre
            pf[i] = tick
            dec_q.append(i)
            pre = None
        if dec and dec[1] == tick:
            i, _ = dec
            pe[i] = tick
            dec = None
        for i in range(6):
            if i * spacing * TICKS == tick:
                shared_q.append(i)
                pre_q.append(i)
        if shared is None and shared_q:
            i = shared_q.popleft()
            shared = (i, tick + work[i][0] * TICKS, "prefill")
        if pre is None and pre_q:
            i = pre_q.popleft()
            pre = (i, tick + int(TICKS * work[i][0] / share))
        if dec is None and dec_q:
            i = dec_q.popleft()
            dec = (i, tick + int(TICKS * (work[i][1] + handoff) / (1 - share)))
        tick += 1
    return sf, se, pf, pe


def expected_rows():
    rows = {}
    for (name, work), spacing, share, handoff in itertools.product(
            WORKLOADS.items(), (0, 1, 3, 10), (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
            (Fraction(0), Fraction(1, 2), Fraction(2))):
        values = trace(work, spacing, share, handoff)
        for i in range(6):
            key = (name, str(spacing), str(share), str(handoff), str(i + 1))
            rows[key] = tuple(str(Fraction(column[i], TICKS)) for column in values)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("results.csv"))
    args = parser.parse_args(argv)
    try:
        expected = expected_rows()
        seen = set()
        with args.csv.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("unexpected CSV columns")
            for line, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"line {line}: malformed row")
                key = tuple(row[name] for name in FIELDS[:5])
                if key not in expected or key in seen:
                    raise ValueError(f"line {line}: unexpected or duplicate grid key {key}")
                actual = tuple(row[name] for name in FIELDS[5:])
                if actual != expected[key]:
                    raise ValueError(f"line {line}: {key}: got {actual}, expected {expected[key]}")
                seen.add(key)
        if len(seen) != len(expected):
            raise ValueError(f"missing {len(expected) - len(seen)} grid rows")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {len(seen)} rows using independent {TICKS}-tick grid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
