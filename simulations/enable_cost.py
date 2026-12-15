"""P1 synthesized stage enables and deterministic phase sensitivity."""

from itertools import product
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
from statistics import median
from simulations.elastic import enables, ROOT


def network(style):
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(
            Path(__file__).with_name("logic") / "stage_enable.v", path / "input.v"
        )
        script = f"read_verilog input.v; chparam -set STYLE {style} stage_enable; synth -top stage_enable -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=180)
        net = json.loads((path / "output.json").read_text())["modules"]["stage_enable"]
    mask = (1 << 8192) - 1
    wires = {}
    for i, pin in enumerate(
        net["ports"]["valid"]["bits"] + net["ports"]["sink"]["bits"]
    ):
        width = 1 << i
        wires[pin] = (mask // ((1 << width) + 1) << width, 0)
    gates = {c["connections"]["Y"][0]: c for c in net["cells"].values()}

    def bit(pin):
        if pin not in wires:
            cell = gates[pin]
            kind = cell["type"]
            a, da = bit(cell["connections"]["A"][0])
            if kind == "$_NOT_":
                wires[pin] = (mask ^ a, da + 1)
            else:
                b, db = bit(cell["connections"]["B"][0])
                wires[pin] = ({"$_AND_": a & b, "$_OR_": a | b}[kind], max(da, db) + 1)
        return wires[pin]

    outputs = [bit(pin) for pin in net["ports"]["move"]["bits"]]
    table = []
    for pattern in range(8192):
        actual = sum(((v >> pattern) & 1) << i for i, (v, _) in enumerate(outputs))
        ref = enables(
            "elastic" if style else "occupied",
            [(pattern >> i) & 1 for i in range(12)],
            pattern >> 12,
        )
        if actual != sum(x << i for i, x in enumerate(ref)):
            raise ArithmeticError("enable mismatch")
        table.append(actual)
    return dict(cells=len(gates), depth=max(d for _, d in outputs)), table


def cycles(r, table, stalled, src, issue, sink, *, beats=320, activation=None):
    if beats <= 0 or beats % (2 * r):
        raise ValueError("partial group")
    length = 2 * r
    sent = captured = pipe = retired = 0
    offer = beat = False
    issued = 0
    for t in range(10 * beats + 100):
        supplied = activation.tick(t, issued) if activation is not None else True
        available = (t + sink) % 9 not in (2, 3, 4)
        move = table[pipe + 4096 * available]
        retired += int(available and bool(pipe & 2048))
        if retired == beats:
            return t + 1
        take = (
            beat
            and supplied
            and bool(move & 1)
            and (not stalled or (t + issue) % 11 not in (1, 2, 3))
        )
        issued += int(take)
        pipe = (pipe & ~move) | (((pipe << 1) | int(take)) & move)
        offer = offer or (sent < beats and (not stalled or (t + src) % 7 not in (2, 3)))
        # Bank ownership is checked at cycle start, before either cursor advances.
        push = offer and sent // length < captured // length + 2
        pop = (not beat or take) and captured // length < sent // length
        sent += push
        captured += pop
        offer = offer and not push
        beat = pop or (beat and not take)
        if captured != retired + pipe.bit_count() + beat:
            raise ArithmeticError("lost beat")
    raise TimeoutError("tile")


def run():
    circuits, tables = zip(*(network(style) for style in range(3)))
    if tables[1] != tables[2]:
        raise ArithmeticError("local networks")
    prior = json.loads((ROOT / "elastic.json").read_text())["rows"]
    rows = []
    for r, stalled in product((4, 8), (False, True)):
        phases = product(
            range(7 if stalled else 1), range(11 if stalled else 1), range(9)
        )
        pairs = [
            [cycles(r, table, stalled, *phase) for table in tables[:2]]
            for phase in phases
        ]
        if pairs[0] != [
            next(
                x["cycles"]
                for x in prior
                if x["policy"] == p and x["r"] == r and x["stalled"] == stalled
            )
            for p in ("occupied", "elastic")
        ]:
            raise ArithmeticError("baseline")
        budget = [1 - b / a for a, b in pairs]
        rows.append(
            dict(
                r=r,
                stalled=stalled,
                budget=[min(budget), median(budget), max(budget)],
                pairs=pairs,
            )
        )
    return dict(networks=list(circuits), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
