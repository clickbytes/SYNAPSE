"""Choose active P1 tile and grouping within a fixed physical allocation."""

import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments/phase2"
KEYS = ("slots", "shared", "early", "rows", "contexts", "resident")
TARGETS = ("request", "first", "last")


def key(row):
    return tuple(row["genes"][k] for k in KEYS)


def choices(table, provision, penalty):
    slots, shared, early, maximum, contexts, resident = key(provision)
    # Smaller configurations supply only timing, never a capacity rebate.
    sizes = [x for x in (4, 8, 16, 32, 64) if x <= maximum]

    def active(rows, width):
        return table[(slots, shared, early, rows, width, resident)]

    requests = []
    for p, d, width in product(sizes, sizes, [1, 3] if contexts == 3 else [1]):
        total = (
            active(p, width)["prefill"] + active(d, 1)["decode"] + penalty * (p != d)
        )
        requests.append((total, p, d, width))
    pairs = []
    for rows, width in product(sizes, [1, 2] if contexts >= 2 else [1]):
        record = active(rows, width)
        pairs.append((record["first"], record["last"], rows, width))
    request = min(requests)
    first = min(pairs)
    last = min(pairs, key=lambda x: x[1:])
    if any(v > provision[t] for v, t in zip((request[0], first[0], last[1]), TARGETS)):
        raise ValueError("lost fixed policy")
    return dict(
        request=request[0],
        first=first[0],
        last=last[1],
        prompt_policy=list(request[1:]),
        first_policy=list(first),
        last_policy=list(last),
    )


def run():
    rows = json.loads((ROOT / "composition.json").read_text())["rows"]
    table = {key(r): r for r in rows if "overflow" not in r}
    for penalty in [0, 100000]:
        records = [
            dict(index=i, **choices(table, r, penalty))
            for i, r in enumerate(rows)
            if "overflow" not in r
        ]
        minima = {k: min(r[k] for r in records) for k in TARGETS}
        common = [
            r["index"] for r in records if all(r[k] == v for k, v in minima.items())
        ]
        yield dict(penalty=penalty, minima=minima, common=common, records=records)


if __name__ == "__main__":
    print(json.dumps(list(run()), separators=(",", ":")))
