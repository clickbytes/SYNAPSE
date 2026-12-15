"""Read-before-write timing, control and packed register checks."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from simulations.cell_area import LOGIC, ROOT, library, mapped
from simulations.row_control import Machine, synthesize
from simulations.compact import verify
from simulations.resident import workload, evaluate
from simulations.depth import FIELDS


def collisions():
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(LOGIC / "packed_store.v", path / "input.v")
        script = "read_verilog input.v; synth -top packed_store -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=180)
        machine = Machine(
            json.loads((path / "output.json").read_text())["modules"]["packed_store"]
        )
    state = (0,) * len(machine.regs)

    def edge(slot, part, data):
        nonlocal state
        values = {"0": 0, "1": 1}
        for p, v in zip(machine.regs, state, strict=True):
            values[p["Q"]] = v
        for name, value in dict(
            write=1,
            wr_bank=slot >> 2,
            rd_bank=slot >> 2,
            wr_lane=slot % 4,
            rd_lane=slot % 4,
            wr_part=part,
            chunk=data,
        ).items():
            for i, pin in enumerate(machine.ports[name]):
                values[pin] = (value >> i) & 1
        (old,), state = machine.evaluate(values, ["block"])
        return old

    mask = (1 << 1024) - 1
    for i in range(8):
        edge(i, 0, mask - i)
        edge(i, 1, (1 << 655) + i)
    for i in range(8):
        high = ((1 << 655) + i) << 1024
        if edge(i, 0, i) != high + mask - i or edge(i, 1, 0) != high + i:
            raise ArithmeticError("old payload")
    return 8


def run(lib):
    states = verify(synthesize(8, compact=True, turnover=True), turnover=True)
    tested = collisions()
    ctrl = mapped(lib, library(lib), "joined", 8, 64, compact=True, turnover=True)
    ref = json.loads((ROOT / "cell-area.json").read_text())["rows"][0]
    area = ctrl["area"] + ref["packed"]["area"]
    prior = json.loads((ROOT / "depth.json").read_text())
    work, fixed, _ = workload()

    def key(shape, row, mode):
        return (*shape, 8, 64, row["bus"], row["stalled"], 1, 0, 0, 0, 0, 1, 0, *mode)

    rows = []
    modes = [(), (1,)]
    results = evaluate(
        [key(shape, row, m) for shape in work for row in prior["rows"] for m in modes],
        account=True,
    )
    for row in prior["rows"]:
        for m in modes:
            totals = dict.fromkeys(FIELDS, 0)
            for shape, freq in work.items():
                for k, v in zip(FIELDS, results[key(shape, row, m)], strict=True):
                    totals[k] += 4 * freq * v
            totals["cycles"] += sum(fixed)
            if not m and totals != row["designs"]["8"]:
                raise ArithmeticError("C-0121")
        r4 = row["designs"]["r4"]["cycles"]
        rows.append(
            dict(
                bus=row["bus"],
                stalled=row["stalled"],
                r4=r4,
                original=row["designs"]["8"]["cycles"],
                turnover=totals,
                relative_efficiency=r4 * ref["total"] / (totals["cycles"] * area),
            )
        )
    return dict(
        states=states, collision_slots=tested, joined=ctrl, total=area, rows=rows
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
