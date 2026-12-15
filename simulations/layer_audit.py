"""Read-only Discovery II regression. These scenarios are no longer held out."""

import json
from statistics import median
from collections import Counter
from pathlib import Path
from hashlib import sha256

ROOT = Path("experiments/discovery3")


def run():
    path = Path("experiments/discovery/validation.json")
    rows = json.loads(path.read_text())["cases"]
    keys = sorted(rows[0]["points"])
    assert len(rows) == 20 and len(keys) == 36
    groups = {}
    for name, pool in (("all", keys), ("layouts", ["110011", "111011"])):
        totals = {k: sum(r["points"][k]["cycles"] for r in rows) for k in pool}
        fixed = min(totals, key=totals.get)
        best = [min(r["points"][k]["cycles"] for k in pool) for r in rows]
        winners = Counter(
            k for r, n in zip(rows, best) for k in pool if r["points"][k]["cycles"] == n
        )
        regret = {}
        for k in pool:
            losses = [r["points"][k]["cycles"] / n - 1 for r, n in zip(rows, best)]
            regret[k] = dict(median=median(losses), worst=max(losses))
        groups[name] = dict(
            fixed=fixed,
            totals=totals,
            wins=winners,
            oracle=sum(best),
            recoverable=1 - sum(best) / totals[fixed],
            regret=regret,
        )
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), **groups)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
