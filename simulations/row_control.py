"""Exhaustive binary-state replay of a generic Yosys bank control netlist."""

from collections import deque
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

SOURCE = Path(__file__).with_name("logic") / "row_control.v"


def synthesize(
    rows,
    mutation=False,
    *,
    drain=False,
    ignore_idle=False,
    issue=False,
    early=False,
    hold=False,
    drop=False,
    compact=False,
    turnover=False,
):
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not tool:
        raise RuntimeError("missing Yosys")
    source = (SOURCE.with_name("compact.v") if compact else SOURCE).read_text()
    if turnover:
        if not compact or rows != 8:
            raise ValueError("turnover geometry")
        source = "`define TURNOVER\n" + source
    if hold:
        issue = True
        source = "`define HOLD\n" + source
        if drop:
            source = source.replace(
                "if (advance) flight <= {flight[10:0], issue};",
                "if (advance) flight <= {flight[10:0], issue}; else flight[11] <= 0;",
            )
    if issue:
        source = "`define ISSUE\n" + source
        if early:
            source = source.replace("complete = flight[11]", "complete = flight[10]")
    if drain or issue:
        source = "`define DRAIN\n" + source
    if ignore_idle:
        source = source.replace("request && idle &&", "request &&")
    if mutation:
        source = source.replace("out_valid && out_ready", "out_valid")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "input.v").write_text(source)
        script = f"read_verilog input.v; chparam -set ROWS {rows} row_control; synth -top row_control -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=180)
        return json.loads((path / "output.json").read_text())["modules"]["row_control"]


class Machine:
    def __init__(self, net):
        self.ports = {k: v["bits"] for k, v in net["ports"].items()}
        self.regs = []
        self.gates = {}
        for cell in net["cells"].values():
            kind = cell["type"]
            pins = {k: v[0] for k, v in cell["connections"].items()}
            if kind in ("$_SDFFE_PP0P_", "$_SDFF_PP0_", "$_DFFE_PP_"):
                if pins["C"] != self.ports["clk"][0]:
                    raise ValueError("clock")
                self.regs.append(pins)
            else:
                self.gates[pins["Y"]] = (kind, pins)

    def step(
        self,
        state,
        reset,
        eight,
        valid,
        ready,
        request=0,
        idle=0,
        last_column=19,
        advance=1,
    ):
        values = {"0": 0, "1": 1}
        for p, v in zip(self.regs, state, strict=True):
            values[p["Q"]] = v
        for name, value in zip(
            ("reset", "eight", "in_valid", "out_ready"), (reset, eight, valid, ready)
        ):
            values[self.ports[name][0]] = value

        if "advance" in self.ports:
            values[self.ports["advance"][0]] = advance
        if "ack" in self.ports:
            values[self.ports["request"][0]] = request
            if "issue" in self.ports:
                for i, pin in enumerate(self.ports["last_column"]):
                    values[pin] = (last_column >> i) & 1
            else:
                values[self.ports["idle"][0]] = idle

        names = [
            "in_ready",
            "out_valid",
            "wr_bank",
            "wr_lane",
            "wr_part",
            "rd_bank",
            "rd_lane",
            "rd_half",
        ]
        if "ack" in self.ports:
            names.append("ack")
        if "issue" in self.ports:
            names.extend(("slot_ready", "issue", "row", "column", "complete", "idle"))
        return self.evaluate(values, names)

    def evaluate(self, values, names):
        """Evaluate selected outputs and next register state from driven pins."""

        def bit(pin):
            if pin == "x":
                raise ArithmeticError("consumed undefined netlist bit")
            if pin not in values:
                kind, p = self.gates[pin]
                a = bit(p["A"])
                if kind == "$_NOT_":
                    v = 1 - a
                elif kind == "$_MUX_":
                    v = bit(p["B"]) if bit(p["S"]) else a
                elif kind == "$_AND_":
                    v = a & bit(p["B"])
                elif kind == "$_OR_":
                    v = a | bit(p["B"])
                elif kind == "$_XOR_":
                    v = a ^ bit(p["B"])
                else:
                    raise ValueError(kind)
                values[pin] = v
            return values[pin]

        def port(name):
            return sum(bit(b) << i for i, b in enumerate(self.ports[name]))

        outputs = tuple(map(port, names))
        after = tuple(
            0
            if bit(p.get("R", "0"))
            else bit(p["D"])
            if bit(p.get("E", "1"))
            else bit(p["Q"])
            for p in self.regs
        )
        return outputs, after


def verify(net, fixed):
    machine = Machine(net)
    initial = (0,) * len(machine.regs)
    roots = [machine.step(initial, 1, e, 0, 0)[1] for e in range(2)]
    queue = deque((roots[e], fixed or 4 << e, 0, 0, 0) for e in range(2))
    seen = set()
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        state, r, head, tail, depth = node
        length = 2 * r
        # Absolute FIFO group indices modulo two, not RTL full flags.
        can_write = int(depth < 2)
        can_read = int(depth > 0)
        expected = (
            can_write,
            can_read,
            (head // length + depth) % 2,
            tail // 2,
            tail % 2,
            head // length,
            head % r,
            (head % length) // r,
        )
        for reset, e, v, a in product(range(2), repeat=4):
            out, nxt = machine.step(state, reset, e, v, a)
            if reset:
                if out[:2] != (0, 0) or nxt != roots[e]:
                    raise AssertionError("reset")
                continue
            if out != expected or (can_write and can_read and out[2] == out[5]):
                raise AssertionError("address or handshake")
            h = head + can_read * a
            t = tail + can_write * v
            remaining = depth + t // length - (h // length - head // length)
            queue.append((nxt, r, h % (2 * length), t % length, remaining))
    for e in range(2):
        r = fixed or 4 << e
        state = roots[e]
        steady = set()
        for cycle in range(20 * r):
            if cycle >= 2 * r:
                steady.add(state)
            out, state = machine.step(state, 0, e, 1, 1)
            if out[:2] != (1, int(cycle >= 2 * r)):
                raise AssertionError("bubble")
        if state not in steady:
            raise AssertionError("steady state did not repeat")
    return dict(
        states=len(seen),
        transitions=16 * len(seen),
        registers=len(machine.regs),
        logic=len(machine.gates),
    )


def run():
    rows = {str(r): verify(synthesize(r), r) for r in (0, 4, 8)}
    try:
        verify(synthesize(0, True), 0)
    except AssertionError as exc:
        if str(exc) != "address or handshake":
            raise
    else:
        raise AssertionError("mutation survived")
    return dict(designs=rows, mutation_rejected=True)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
