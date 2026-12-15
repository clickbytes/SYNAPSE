"""Turnover ablation with backtraced structural D arrival envelopes."""

import json
from pathlib import Path
import tempfile
import sys
from simulations.buffer_tree import check, insert
from simulations.cell_area import ROOT, library, mapped
from simulations.load_screen import screen, tables
from simulations.slew import propagate
from simulations.forward import replay


def analyze(net, lib, record, r, baseline):
    names = set(record["cells"]) | {"BUF_X1"}
    db = tables(lib, names)
    trans = tables(lib, names, transitions=True)[1]
    out = insert(net, db[0], packed=True)
    stats = check(net, out, db[0])
    area = round(record["area"] + float(library(lib)["BUF_X1"]) * stats["buffers"], 3)
    times = []
    paths = []
    for load in (2, 10):
        path = {}
        timing = propagate(out, db, trans, load, trace=path)
        if (
            timing["clamped"]
            or screen(out, db, load)["over"]
            or timing["d_pins"] != record["cells"]["DFF_X1"]
        ):
            raise ArithmeticError("coverage")
        times.append(timing)
        paths.append(path)
    row = dict(r=r, packed=True, **stats, area=area, times=times)
    if baseline is not None and row != baseline:
        raise ArithmeticError("C-0127")
    return dict(**row, paths=paths)


def run(lib):
    ref = json.loads((ROOT / "forward.json").read_text())["mapping"]
    old = json.loads((ROOT / "slew.json").read_text())[1::2]
    fixture = replay(8, 64, ablate=True)
    rows = []
    areas = library(lib)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.json"
        for i, (r, b) in enumerate(((4, 128), (8, 64), (8, 64))):
            record = mapped(lib, areas, "forward", r, b, netlist=path, ablate=i == 2)
            if i < 2 and record != ref[i]:
                raise ArithmeticError("mapping")
            rows.append(
                analyze(
                    json.loads(path.read_text())["modules"]["forward"],
                    lib,
                    record,
                    r,
                    old[i] if i < 2 else None,
                )
            )
    (case,) = [
        x
        for x in json.loads((ROOT / "turnover.json").read_text())["rows"]
        if x["bus"] == 128 and x["stalled"]
    ]
    return dict(
        fixture=fixture,
        ablation_mapping=record,
        cycles=[case["r4"], case["turnover"]["cycles"], case["original"]],
        designs=["R4", "R8", "R8 without turnover"],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
