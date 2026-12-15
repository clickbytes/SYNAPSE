"""Verify the preregistered phase-priority grid with discrete tick stepping."""

import argparse
import csv
import itertools
from collections import deque
from fractions import Fraction
from pathlib import Path

TICKS = 12
FIELDS = ("workload", "spacing", "fraction", "quantum", "request", "ideal_first",
          "shared_first", "shared_end", "split_first", "split_end")
WORK = {"balanced": [(1, 1)] * 6, "decode-heavy": [(1, 4)] * 6,
        "prefill-heavy": [(4, 1)] * 6, "alternating": [(1, 4), (4, 1)] * 3}


def tick_trace(work, spacing, share, quantum):
    ideal_wait, shared_prefill, shared_decode, split_prefill, split_decode = (deque() for _ in range(5))
    ideal = shared = pre = dec = None
    ideal_first, shared_first, shared_end, split_first, split_end = ([None] * 6 for _ in range(5))
    remaining = [d * TICKS for _, d in work]
    tick = 0
    while any(v is None for v in shared_end) or any(v is None for v in split_end):
        if ideal and ideal[1] == tick:
            ideal_first[ideal[0]] = tick
            ideal = None
        if shared and shared[1] == tick:
            i, _, kind, amount = shared
            if kind == "prefill":
                shared_first[i] = tick
                shared_decode.append(i)
            else:
                remaining[i] -= amount
                if remaining[i]:
                    shared_decode.appendleft(i)
                else:
                    shared_end[i] = tick
            shared = None
        if pre and pre[1] == tick:
            i = pre[0]
            split_first[i] = tick
            split_decode.append(i)
            pre = None
        if dec and dec[1] == tick:
            split_end[dec[0]] = tick
            dec = None
        for i in range(6):
            if i * spacing * TICKS == tick:
                ideal_wait.append(i)
                shared_prefill.append(i)
                split_prefill.append(i)
        if ideal is None and ideal_wait:
            i = ideal_wait.popleft()
            ideal = (i, tick + work[i][0] * TICKS)
        if shared is None:
            if shared_prefill:
                i = shared_prefill.popleft()
                shared = (i, tick + work[i][0] * TICKS, "prefill", 0)
            elif shared_decode:
                i = shared_decode.popleft()
                amount = min(remaining[i], int(quantum * TICKS))
                shared = (i, tick + amount, "decode", amount)
        if pre is None and split_prefill:
            i = split_prefill.popleft()
            pre = (i, tick + int(TICKS * work[i][0] / share))
        if dec is None and split_decode:
            i = split_decode.popleft()
            dec = (i, tick + int(TICKS * work[i][1] / (1 - share)))
        tick += 1
    return ideal_first, shared_first, shared_end, split_first, split_end


def expected_rows():
    result = {}
    for (name, work), spacing, share, quantum in itertools.product(
            WORK.items(), (0, 1, 3, 10), (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
            (Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4))):
        events = tick_trace(work, spacing, share, quantum)
        for i in range(6):
            key = (name, str(spacing), str(share), str(quantum), str(i + 1))
            result[key] = tuple(str(Fraction(times[i], TICKS)) for times in events)
    return result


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
    print(f"verified {len(seen)} rows using independent {TICKS}-tick steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
