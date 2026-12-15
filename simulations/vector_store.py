"""Verify every physical vector bit and enumerate the control product states."""

from collections import Counter, deque
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from simulations.row_control import Machine
from simulations.joint import Delivery


def synth(r, b):
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(
            Path(__file__).with_name("logic") / "vector_store.v", path / "input.v"
        )
        script = f"read_verilog input.v; chparam -set R {r} -set B {b} vector_store; synth -top vector_store -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=180)
        return json.loads((path / "output.json").read_text())["modules"]["vector_store"]


class Store:
    def __init__(self, net, b):
        m = self.m = Machine(net)
        inputs = m.ports["chunk"]
        width = 8 * b
        if len(inputs) != width or len(m.ports["vector_out"]) != 4096:
            raise ValueError("width")
        drivers = {p["Q"]: p for p in m.regs}
        control = set(drivers)
        enables = {}
        selectors = set()
        self.select_loads = Counter()
        self.enable_loads = Counter()
        self.input_loads = Counter()
        for i, pin in enumerate(m.ports["vector_out"]):
            kind, p = m.gates.pop(pin)
            if kind != "$_MUX_":
                raise ValueError("selector")
            selectors.add(p["S"])
            self.select_loads[p["S"]] += 1
            for bank, side in enumerate(("A", "B")):
                q = p[side]
                control.remove(q)
                reg = drivers[q]
                self.enable_loads[reg["E"]] += 1
                self.input_loads[reg["D"]] += 1
                if reg["D"] != inputs[i % width] or "R" in reg:
                    raise ValueError("payload wiring")
                index = bank * (512 // b) + i // width
                if enables.setdefault(index, reg["E"]) != reg["E"]:
                    raise ValueError("split write")
        m.regs = [p for p in m.regs if p["Q"] in control]
        (selector,) = selectors
        m.ports["bank"] = [selector]
        m.ports["writes"] = [enables[i] for i in range(len(enables))]
        self.zero = (0,) * len(m.regs)

    def step(self, state, reset, valid, ready):
        pins = {"0": 0, "1": 1}
        for reg, v in zip(self.m.regs, state, strict=True):
            pins[reg["Q"]] = v
        for key, v in zip(("reset", "in_valid", "out_ready"), (reset, valid, ready)):
            pins[self.m.ports[key][0]] = v
        return self.m.evaluate(pins, ("in_ready", "out_valid", "bank", "writes"))


def check(store, r, b):
    n = 512 // b
    queue = deque([(store.zero, 0, 0, 0, 0)])
    seen = set()
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        state, bank, depth, part, uses = node
        for reset, valid, ready in product(range(2), repeat=3):
            out, nxt = store.step(state, reset, valid, ready)
            fill = not reset and depth < 2
            drain = not reset and depth > 0
            write = fill and valid
            consume = drain and ready
            addr = ((bank + depth) % 2) * n + part
            if out != (fill, drain, bank, (1 << addr) if write else 0):
                raise ArithmeticError("control")
            if reset:
                if nxt != store.zero:
                    raise ArithmeticError("reset")
                continue
            pushed, chunk = divmod(part + write, n)
            popped, use = divmod(uses + consume, r)
            queue.append((nxt, bank ^ popped, depth + pushed - popped, chunk, use))
    return len(seen)


def timing(store, r, b, width, paused):
    count = width // 8
    ref = Delivery(r, b, count)
    state = store.zero
    sent = issued = 0
    for t in range(10 * count):
        valid = sent < count // r * (512 // b)
        ready = not paused or t % 11 not in (1, 2, 3)
        (accept, supply, bank, writes), state = store.step(state, 0, valid, ready)
        if supply != ref.tick(t, issued) or (supply and bank != issued // r % 2):
            raise ArithmeticError("delivery")
        sent += int(valid and accept)
        issued += int(supply and ready)
        if issued == count:
            if sent != count // r * (512 // b):
                raise ArithmeticError("traffic")
            return t + 1
    raise TimeoutError("store")


def run():
    rows = []
    for r, b in ((4, 64), (4, 128), (8, 64)):
        net = synth(r, b)
        store = Store(net, b)
        states = check(store, r, b)
        durations = [
            timing(store, r, b, w, p) for w in (2560, 4096, 9728) for p in (False, True)
        ]
        pins = net["ports"]["chunk"]["bits"]
        pins[0], pins[1] = pins[1], pins[0]
        try:
            Store(net, b)
        except ValueError as exc:
            if str(exc) != "payload wiring":
                raise
        else:
            raise AssertionError("mutation survived")
        rows.append(
            dict(
                r=r,
                b=b,
                states=states,
                transitions=states * 8,
                cycles=durations,
                control_regs=len(store.m.regs),
                control_logic=len(store.m.gates),
                payload_regs=sum(store.input_loads.values()),
                output_muxes=sum(store.select_loads.values()),
                payload_fanout={
                    k: dict(min=min(c.values()), max=max(c.values()), signals=len(c))
                    for k, c in [
                        ("select", store.select_loads),
                        ("enable", store.enable_loads),
                        ("input", store.input_loads),
                    ]
                },
                mutation_rejected=True,
            )
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
