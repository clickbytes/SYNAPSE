"""Registered producer stage versus the three frozen P1 controls."""

import json
from pathlib import Path
import sys
import tempfile
from simulations.cone import analyze, ROOT, mapped, replay, library
from simulations.resident import evaluate, workload


def cycles():
    work, fixed, _ = workload()
    modes = ((4, 128), (8, 64, 1, 0, 1), (8, 64, 1), (8, 64, 1, 0, 2))

    def key(shape, d):
        return (*shape, *d[:2], 128, 1, 1, 0, 0, 0, 0, *d[2:])

    times = evaluate([key(shape, d) for d in modes for shape in work])
    return [
        sum(fixed) + 4 * sum(n * times[key(shape, d)][0] for shape, n in work.items())
        for d in modes
    ]


def run(lib, folder=None):
    ref = json.loads((ROOT / "cone.json").read_text())
    counts = cycles()
    if counts[:3] != ref["cycles"]:
        raise ArithmeticError("C-0128")
    fixture = replay(8, 64, ablate=True, ingress=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(folder or tmp) / "ingress-net.json"
        if folder:
            rec = json.loads((path.parent / "ingress-map.json").read_text())
        else:
            rec = mapped(
                lib,
                library(lib),
                "forward",
                8,
                64,
                netlist=path,
                ablate=True,
                ingress=True,
            )
        row = analyze(
            json.loads(path.read_text())["modules"]["forward"], lib, rec, 8, None
        )
    return dict(
        designs=ref["designs"] + ["R8 ingress"],
        cycles=counts,
        fixture=fixture,
        mapping=rec,
        row=row,
        relative_efficiency=counts[0]
        * ref["rows"][0]["area"]
        / (counts[-1] * row["area"]),
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
