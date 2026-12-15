"""Independently verify the frozen overhead grid using integer tick steps."""

import argparse
import csv
import itertools
from collections import deque
from fractions import Fraction
from pathlib import Path

TICKS = 12
FIELDS = ("workload", "spacing", "fraction", "quantum", "overhead", "request",
          "ideal_first", "shared_first", "shared_end", "split_first", "split_end", "fragments")
WORK = {"balanced": [(1, 1)] * 6, "decode-heavy": [(1, 4)] * 6,
        "prefill-heavy": [(4, 1)] * 6, "alternating": [(1, 4), (4, 1)] * 3}


def tick_trace(work, spacing, share, quantum, overhead):
    n = len(work)
    iq, sq, dq, pq, tq = (deque() for _ in range(5))
    ideal = shared = prefill = decode = None
    times = [[None] * n for _ in range(5)]
    left = [d * TICKS for _, d in work]
    fragments = 0
    tick = 0
    while any(v is None for v in times[2]) or any(v is None for v in times[4]):
        if ideal and ideal[1] == tick:
            times[0][ideal[0]] = tick
            ideal = None
        if shared and shared[1] == tick:
            i, _, kind, amount = shared
            if kind == "prefill":
                times[1][i] = tick
                dq.append(i)
            else:
                left[i] -= amount
                if left[i]:
                    dq.appendleft(i)
                else:
                    times[2][i] = tick
            shared = None
        if prefill and prefill[1] == tick:
            i = prefill[0]
            times[3][i] = tick
            tq.append(i)
            prefill = None
        if decode and decode[1] == tick:
            times[4][decode[0]] = tick
            decode = None
        for i in range(n):
            if i * spacing * TICKS == tick:
                iq.append(i)
                sq.append(i)
                pq.append(i)
        if ideal is None and iq:
            i = iq.popleft()
            ideal = (i, tick + work[i][0] * TICKS)
        if shared is None:
            if sq:
                i = sq.popleft()
                shared = (i, tick + work[i][0] * TICKS, "prefill", 0)
            elif dq:
                i = dq.popleft()
                amount = min(left[i], int(quantum * TICKS))
                fragments += 1
                shared = (i, tick + int(overhead * TICKS) + amount, "decode", amount)
        if prefill is None and pq:
            i = pq.popleft()
            prefill = (i, tick + int(TICKS * work[i][0] / share))
        if decode is None and tq:
            i = tq.popleft()
            decode = (i, tick + int(TICKS * work[i][1] / (1 - share)))
        tick += 1
    return times, fragments


def expected_rows():
    result = {}
    grid = itertools.product(WORK.items(), map(Fraction, (0, 1, 3, Fraction(7, 2), 10)),
                             (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
                             map(Fraction, (Fraction(1, 2), 1, 2, 4)),
                             map(Fraction, (0, Fraction(1, 4), Fraction(1, 2), 1)))
    witness = [(("boundary-witness", [(1, 4)] * 2), Fraction(7, 2), Fraction(1, 2),
                Fraction(2), Fraction(h)) for h in (0, 1)]
    for (name, work), spacing, share, quantum, overhead in itertools.chain(grid, witness):
        times, fragments = tick_trace(work, spacing, share, quantum, overhead)
        for i in range(len(work)):
            key = (name, str(spacing), str(share), str(quantum), str(overhead), str(i + 1))
            result[key] = tuple(str(Fraction(col[i], TICKS)) for col in times) + (str(fragments),)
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
                if None in row or any(v is None for v in row.values()):
                    raise ValueError(f"line {line}: malformed row")
                key = tuple(row[name] for name in FIELDS[:6])
                if key not in expected or key in seen:
                    raise ValueError(f"line {line}: unexpected or duplicate key {key}")
                actual = tuple(row[name] for name in FIELDS[6:])
                if actual != expected[key]:
                    raise ValueError(f"line {line}: {key}: got {actual}, expected {expected[key]}")
                seen.add(key)
        if len(seen) != len(expected):
            raise ValueError(f"missing {len(expected) - len(seen)} rows")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"verification failed: {exc}\n")
    print(f"verified {len(seen)} rows using independent {TICKS}-tick steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
