"""Partition matrix issue cycles for an R8 rolling slot sweep."""

import json
from simulations.resident import ROOT, workload, evaluate

FIELDS = "cycles early drain blocked masked activation weight issued denied".split()
DESIGNS = {
    "r4": (4, 128),
    "r8": (8, 64),
    **{str(i): (8, 64, 1, i - 8) for i in range(8, 17)},
}


def run():
    work, fixed, _ = workload()
    prior = json.loads((ROOT / "compact.json").read_text())

    def case(shape, row, d):
        return (*shape, *d[:2], row["bus"], row["stalled"], 1, 0, 0, 0, 0, *d[2:])

    cases = [
        case(shape, row, d)
        for row in prior["rows"]
        for d in DESIGNS.values()
        for shape in work
    ]
    results = evaluate(cases, account=True)
    rows = []
    for row in prior["rows"]:
        designs = {}
        for name, d in DESIGNS.items():
            totals = dict.fromkeys(FIELDS, 0)
            for shape, freq in work.items():
                values = results[case(shape, row, d)]
                if (
                    sum(values[2:8]) != values[0]
                    or values[7] != shape[0] * shape[1] // 8
                ):
                    raise ArithmeticError("matrix accounting")
                for k, v in zip(FIELDS, values, strict=True):
                    totals[k] += 4 * freq * v
            totals["cycles"] += sum(fixed)
            if (
                name in ("r4", "r8", "8")
                and totals["cycles"] != row["compact" if name == "8" else name]
            ):
                raise ArithmeticError("C-0120")
            designs[name] = totals
        rows.append(dict(bus=row["bus"], stalled=row["stalled"], designs=designs))
    return dict(fixed=sum(fixed), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
