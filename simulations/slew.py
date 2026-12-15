"""Load-aware structural arrival and slew envelopes for mapped P1."""

from collections import Counter
from functools import cache
from pathlib import Path
import tempfile
import json
import sys
from simulations.buffer_tree import check, insert
from simulations.cell_area import ROOT, library, mapped
from simulations.load_screen import interpolate, screen, tables


def propagate(net, db, trans, external, *, trace=None):
    pred = {}
    targets = []
    caps, arcs = db
    loads = Counter()
    roots = {"0", "1"}
    outputs = {}
    for port, info in net["ports"].items():
        if info["direction"] == "input":
            roots.update(info["bits"])
        else:
            for i, bit in enumerate(info["bits"]):
                loads[bit] += external
                outputs[port, i] = bit
    drivers = {}
    data = []
    for c in net["cells"].values():
        name = c["type"]
        if name == "$scopeinfo":
            continue
        inputs = {}
        for pin, bits in c["connections"].items():
            if not bits:
                continue
            (bit,) = bits
            if (name, pin) in caps:
                loads[bit] += caps[name, pin]
                inputs[pin] = bit
            else:
                drivers[bit] = (name, pin, inputs)
        if name == "DFF_X1":
            if inputs["CK"] != net["ports"]["clk"]["bits"][0]:
                raise ValueError("clock")
            data.append(inputs["D"])
            if trace is not None:
                targets.append(c["connections"]["Q"][0])
    violations = Counter()

    @cache
    def lookup(key, slew, load):
        a, b = arcs[key], trans[key]
        if not a or sorted(x[0] for x in a) != sorted(x[0] for x in b):
            raise ValueError(key)
        flags = set()

        def value(t):
            _, x, y, _ = t
            if not x[0] <= slew <= x[-1]:
                flags.add("slew")
            if not y[0] <= load <= y[-1]:
                flags.add("load")
            return interpolate(
                t, max(x[0], min(slew, x[-1])), max(y[0], min(load, y[-1]))
            )

        return max(map(value, a)), max(map(value, b)), flags

    @cache
    def arrival(bit):
        if bit in roots:
            return 0, 0.04
        name, pin, inputs = drivers[bit]
        latest = slowest = 0
        for src in ["CK"] if name == "DFF_X1" else inputs:
            at, slew = arrival(inputs[src])
            delay, ramp, flags = lookup((name, pin, src), slew, loads[bit])
            violations.update(flags)
            if trace is not None and (bit not in pred or at + delay > latest):
                pred[bit] = (inputs[src], name, src, pin, delay * 1000)
            latest = max(latest, at + delay)
            slowest = max(slowest, ramp)
        return latest, slowest

    d = max(arrival(bit)[0] for bit in data)
    po, port = max((arrival(bit)[0], k[0]) for k, bit in outputs.items())
    result = dict(
        load_ff=external,
        d_pins=len(data),
        out_pins=len(outputs),
        d_ps=d * 1000,
        out_ps=po * 1000,
        port=port,
        ready_ps=arrival(outputs["in_ready", 0])[0] * 1000,
        clamped=dict(violations),
    )
    if trace is not None:
        idx = max(range(len(data)), key=lambda i: arrival(data[i])[0])
        bit = data[idx]
        labels = {}
        for label, info in net["netnames"].items():
            if not label.startswith("$"):
                for j, wire in enumerate(info["bits"]):
                    labels.setdefault(wire, []).append(f"{label}[{j}]")
        steps = []
        while bit not in roots:
            parent, name, src, pin, ps = pred[bit]
            steps.append(
                dict(cell=name, src=src, pin=pin, ps=ps, names=labels.get(bit, []))
            )
            bit = parent
        if abs(sum(x["ps"] for x in steps) - result["d_ps"]) > 1e-7:
            raise ArithmeticError("path")
        trace.update(
            root=labels.get(bit, [str(bit)]),
            target=labels[targets[idx]],
            steps=steps[::-1],
        )
    arrival.cache_clear()
    return result


def run(lib, folder=None):
    ref = json.loads((ROOT / "forward.json").read_text())["mapping"]
    prior = json.loads((ROOT / "buffer-tree.json").read_text())["rows"]
    names = {"BUF_X1"}.union(*(x["cells"] for x in ref))
    areas = library(lib)
    db = tables(lib, names)
    trans = tables(lib, names, transitions=True)[1]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (r, b) in enumerate(((4, 128), (8, 64))):
            path = Path(folder or tmp) / f"load{r}.json"
            if (
                folder is None
                and mapped(lib, areas, "forward", r, b, netlist=path) != ref[i]
            ):
                raise ArithmeticError("mapping")
            net = json.loads(path.read_text())["modules"]["forward"]
            for packed in (False, True):
                out = insert(net, db[0], packed=packed)
                stats = check(net, out, db[0])
                loads = [screen(out, db, x) for x in (2, 10)]
                area = round(
                    ref[i]["area"] + float(areas["BUF_X1"]) * stats["buffers"], 3
                )
                if (
                    not packed
                    and dict(r=r, **stats, area=area, loads=loads) != prior[i]
                ):
                    raise ArithmeticError("C-0126")
                if any(x["over"] for x in loads):
                    raise ArithmeticError("overload")
                times = [propagate(out, db, trans, x) for x in (2, 10)]
                if any(x["d_pins"] != ref[i]["cells"]["DFF_X1"] for x in times):
                    raise ArithmeticError("coverage")
                rows.append(dict(r=r, packed=packed, **stats, area=area, times=times))
                del out
            del net
    return rows


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
