"""Paired continuous request comparison. Offsets reset at each projection."""

from itertools import product
import json
from simulations.resident import ROOT, evaluate, workload

GEOMETRY = ((4, 128), (8, 64))


def phases(stalled):
    offsets = {(0, 0, i) for i in range(9)}
    if stalled:
        offsets.update((i, 0, 0) for i in range(7))
        offsets.update((0, i, 0) for i in range(11))
        offsets.update((i % 7, i % 11, i % 9) for i in range(1, 33))
    return sorted(offsets)


def run():
    work, fixed, _ = workload()
    old = json.loads((ROOT / "resident.json").read_text())["rows"]
    rows = []
    for bus, stalled, release in product((32, 128), (False, True), (0, 1)):
        offsets = phases(stalled)
        cases = [
            (*shape, r, b, bus, stalled, 1, release, *phase)
            for phase in offsets
            for r, b in GEOMETRY
            for shape in work
        ]
        durations = evaluate(cases)
        pairs = []
        for phase in offsets:
            pair = []
            for r, b in GEOMETRY:
                elapsed = sum(
                    freq
                    * durations[(*shape, r, b, bus, stalled, 1, release, *phase)][0]
                    for shape, freq in work.items()
                )
                pair.append(sum(fixed) + 4 * elapsed)
                if not release and phase == (0, 0, 0):
                    (ref,) = [
                        x
                        for x in old
                        if (x["r"], x["b"], x["bus"], x["stalled"])
                        == (r, b, bus, stalled)
                    ]
                    if pair[-1] != ref["pair"][1]["total"]:
                        raise ArithmeticError("C-0117 mismatch")
            pairs.append(pair)
        margins = [1 - b / a for a, b in pairs]
        rows.append(
            dict(
                bus=bus,
                stalled=stalled,
                release=release,
                wins=sum(v > 0 for v in margins),
                ties=margins.count(0),
                minimum=min(margins),
                maximum=max(margins),
                pairs=pairs,
            )
        )
    return dict(continuous=phases(False), intermittent=phases(True), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run()))
