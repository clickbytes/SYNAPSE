"""Check rolling R8 addresses, then replay the frozen request."""

from collections import deque
from itertools import product
import json
from pathlib import Path
import sys
from simulations.cell_area import ROOT, library, mapped, SHA
from simulations.row_control import Machine, synthesize
from simulations.resident import workload, evaluate


def verify(net, *, turnover=False):
    machine = Machine(net)
    initial = (0,) * len(machine.regs)
    queue = deque([(initial, 0, 0)])
    seen = set()
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        state, w, r = node
        for reset, offer, ready in product(range(2), repeat=3):
            outputs, after = machine.step(state, reset, 1, offer, ready)
            # Absolute block indices relative to the oldest read group.
            free = w // 2 < 8 + max(0, r - 8)
            valid = w // 2 > r % 8
            if turnover and ready and valid and r >= 8:
                free = free or w == 2 * r
            if outputs != (
                free and not reset,
                valid and not reset,
                0,
                w // 2 % 8,
                w % 2,
                0,
                r % 8,
                r // 8,
            ):
                raise ArithmeticError("address or handshake")
            if reset:
                if after != initial:
                    raise ArithmeticError("flush")
                continue
            push, pop = free and offer, valid and ready
            if push and pop and w // 2 % 8 == r % 8:
                if not turnover or r < 8 or w != 2 * r:
                    raise ArithmeticError("overwrite")
            shift = 16 if r + pop == 16 else 0
            queue.append((after, w + push - shift, r + pop - shift))
    return len(seen)


def run(lib):
    states = verify(synthesize(8, compact=True))
    old = json.loads((ROOT / "cell-area.json").read_text())
    if old["sha"] != SHA:
        raise ValueError("library")
    control = mapped(lib, library(lib), "joined", 8, 64, compact=True)
    a, b = old["rows"]
    area = control["area"] + a["packed"]["area"]
    hist, fixed, _ = workload()
    prior = json.loads((ROOT / "resident.json").read_text())
    settings = list(product((32, 64, 128), (False, True)))
    designs = ((4, 128), (8, 64), (8, 64, 1))

    def key(shape, d, bus, s):
        return (*shape, *d[:2], bus, s, 1, 0, 0, 0, 0, *d[2:])

    results = evaluate(
        [
            key(shape, d, bus, s)
            for bus, s in settings
            for d in designs
            for shape in hist
        ]
    )
    rows = []
    for bus, s in settings:
        cycles = []
        for d in designs:
            elapsed = early = 0
            for shape, freq in hist.items():
                t, e = results[key(shape, d, bus, s)]
                elapsed += freq * t
                early += freq * e
            total = 4 * elapsed + sum(fixed)
            if len(d) == 2:
                (baseline,) = [
                    x["pair"][1]
                    for x in prior["rows"]
                    if (x["r"], x["b"], x["bus"], x["stalled"]) == (*d, bus, s)
                ]
                if (total, early * 4) != (baseline["total"], baseline["early_beats"]):
                    raise ArithmeticError("baseline")
            cycles.append(total)
        rows.append(
            dict(
                bus=bus,
                stalled=s,
                r4=cycles[0],
                r8=cycles[1],
                compact=cycles[2],
                relative_efficiency=cycles[0] * a["total"] / (cycles[2] * area),
            )
        )
    return dict(
        states=states,
        joined=control,
        packed=a["packed"]["area"],
        total=area,
        reduction=1 - area / b["total"],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
