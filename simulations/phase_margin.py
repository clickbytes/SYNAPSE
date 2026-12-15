"""Exhaust periodic service offsets and derive equal-efficiency clock bounds."""

from functools import cache
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from simulations.cell_area import ROOT

PHASES = list(product(range(7), range(11), range(9)))
MODES = ((4, 128), (8, 64, 1, 0, 1))


def sweep():
    from simulations.resident import workload, evaluate

    hist, fixed, _ = workload()

    def batch(phases):
        def key(shape, p, d):
            return (*shape, *d[:2], 128, 1, 1, 0, *p, *d[2:])

        results = evaluate(
            [key(shape, p, d) for p in phases for d in MODES for shape in hist]
        )
        return [
            [
                *p,
                *(
                    sum(fixed)
                    + 4
                    * sum(n * results[key(shape, p, d)][0] for shape, n in hist.items())
                    for d in MODES
                ),
            ]
            for p in phases
        ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [
            row
            for part in pool.map(
                batch, [PHASES[i : i + 48] for i in range(0, len(PHASES), 48)]
            )
            for row in part
        ]


def ready_depth(turnover):
    from simulations.joined import build

    m = build(8, 64, compact=True, turnover=turnover).m
    roots = {p["Q"] for p in m.regs} | {"0", "1"}
    for name in ("clk", "reset", "in_valid", "act_valid", "allow_issue", "sink"):
        roots.update(m.ports[name])

    @cache
    def depth(pin):
        if pin in roots:
            return 0
        kind, pins = m.gates[pin]
        return 1 + max(depth(v) for k, v in pins.items() if k != "Y")

    return depth(m.ports["in_ready"][0])


def summarize(rows):
    if [tuple(row[:3]) for row in rows] != PHASES:
        raise ValueError("phase coverage")
    old = json.loads((ROOT / "rank.json").read_text())
    (ref,) = [
        x for x in old["rows"] if x["bus"] == 128 and x["stalled"] and not x["release"]
    ]
    known = {
        tuple(k): v[0] for k, v in zip(old["intermittent"], ref["pairs"], strict=True)
    }
    actual = {tuple(row[:3]): row[3] for row in rows}
    if len(known) != 57 or any(actual[k] != v for k, v in known.items()):
        raise ArithmeticError("R4 control")
    turn = json.loads((ROOT / "turnover.json").read_text())
    (zero,) = [x for x in turn["rows"] if x["bus"] == 128 and x["stalled"]]
    if rows[0][3:] != [zero["r4"], zero["turnover"]["cycles"]]:
        raise ArithmeticError("zero phase")
    a = round(
        json.loads((ROOT / "cell-area.json").read_text())["rows"][0]["total"] * 1000
    )
    b = round(turn["total"] * 1000)
    ratios = [(x * a, y * b) for _, _, _, x, y in rows]
    losses = [1 - den / num for num, den in ratios]
    return dict(
        equal=sum(num > den for num, den in ratios),
        derated=sum(995 * num > 1000 * den for num, den in ratios),
        minimum=min(losses),
        maximum=max(losses),
        worst=rows[losses.index(min(losses))][:3],
        best=rows[losses.index(max(losses))][:3],
    )


def report(rows):
    return dict(
        summary=summarize(rows),
        ready_levels=[ready_depth(x) for x in (False, True)],
        columns=["source", "issue", "sink", "r4", "turnover"],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(report(sweep()), separators=(",", ":")))
