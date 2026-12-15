"""Locked selection, sensitivity and conditional energy budgets."""

from pathlib import Path
import json
from simulations.route_engine import score, keys, FINAL
from simulations.layer_engine import TRAIN
from simulations.route_search import run

ROOT = Path("experiments/routes")


def aggregate(k, cases, latency=2, divisor=1):
    rows = [score(k, c, latency, divisor) for c in cases]
    return tuple(sum(r[f] for r in rows) for f in ("cycles", "backing", "link"))


def energy(row):
    # At 1 GHz a watt supplies 1000 pJ/cycle. Joint budgets reserve half
    # for omitted costs and split the rest equally across six interfaces.
    counts = {
        f: row[f]
        for f in ("macs", "backing", "link", "local", "control", "reduction_adds")
    }
    out = {}
    for w in (15, 25, 50, 75, 150, 250):
        limit = w * 1000 * row["cycles"]
        sole = {f: limit / n if n else None for f, n in counts.items()}
        joint = {f: v / 12 if v else None for f, v in sole.items()}
        spent = sum(counts[f] * v for f, v in joint.items() if v)
        if spent > limit * 0.5000001:
            raise ArithmeticError("energy")
        out[w] = dict(
            total_pJ=limit, sole=sole, joint=joint, remaining_pJ=limit - spent
        )
    return out


def select():
    designs = keys()
    search = run(designs, lambda k: aggregate(k, TRAIN))
    table = search["exhaustive"]["space"]

    def pick(prefix):
        return min(
            (k for k in designs if k.startswith(prefix)), key=lambda k: (table[k][0], k)
        )

    return dict(
        search=search, chosen=pick(""), rows=pick("11011011"), columns=pick("11111011")
    )


def validate(lock):
    shortlist = sorted({lock[x] for x in ("chosen", "rows", "columns")})
    variants = {}
    for latency, divisor in [(2, 1), (1, 1), (4, 1), (2, 2)]:
        table = {k: aggregate(k, FINAL, latency, divisor) for k in keys()}
        best = min(table, key=lambda k: (table[k][0], k))
        variants[f"{latency}/{divisor}"] = dict(
            best=best,
            scores=table,
            regret={k: table[k][0] / table[best][0] - 1 for k in shortlist},
        )
    candidates = sorted(
        set(
            shortlist
            + [k[:8] + format(t, "02b") + k[-1] for k in shortlist for t in range(4)]
            + ["11111011" + format(t, "02b") + "1" for t in range(4)]
        )
    )
    details = {}
    for k in candidates:
        rows = [score(k, c) for c in FINAL]
        details[k] = [dict(events=r, bounds=energy(r)) for r in rows]
    return dict(variants=variants, details=details)


def save(name, data):
    with (ROOT / name).open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["select"]:
        save("selection.json", select())
    elif sys.argv[1:] == ["validate"]:
        save(
            "validation.json",
            validate(json.loads((ROOT / "selection.json").read_text())),
        )
    else:
        lock = select()
        old = json.loads((ROOT / "selection.json").read_text())
        lock["search"]["timing"] = old["search"]["timing"]
        if json.loads(json.dumps(lock)) != old or json.loads(
            json.dumps(validate(lock))
        ) != json.loads((ROOT / "validation.json").read_text()):
            raise ValueError("archive drift")
        print("Route replay matches")
