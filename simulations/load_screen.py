"""Load coverage and fixed-slew combinational delay screen."""

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import cache
import json
from pathlib import Path
import re
import sys
import tempfile
from simulations.cell_area import ROOT, library, mapped


def tables(lib, names, *, transitions=False):
    library(lib)
    parts = re.split(r"^\s*cell\s*\((\w+)\)\s*\{", lib.read_text(), flags=re.M)
    caps = {}
    arcs = defaultdict(list)
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        if name not in names:
            continue
        pins = re.split(r"^\s*pin\s*\((\w+)\)\s*\{", body, flags=re.M)
        for pin, text in zip(pins[1::2], pins[2::2], strict=True):
            if re.search(r"direction\s*:\s*input", text):
                caps[name, pin] = float(
                    re.search(r"\bcapacitance\s*:\s*([\d.]+)", text)[1]
                )
                continue
            for arc in re.split(r"\btiming\s*\(\s*\)\s*\{", text)[1:]:
                found = re.findall(
                    (r"(rise|fall)_transition" if transitions else r"cell_(rise|fall)")
                    + r"\s*\(Timing_7_7\)\s*\{([^}]+)",
                    arc,
                )
                if not found:
                    continue
                src = re.search(r'related_pin\s*:\s*"(\w+)"', arc)[1]
                if sorted(k for k, _ in found) != ["fall", "rise"]:
                    raise ValueError("arc pair")
                for edge, values in found:
                    x, y, *z = [
                        list(map(float, row.split(",")))
                        for row in re.findall(r'"([^"]+)"', values)
                    ]
                    if len(z) != len(x) or any(len(row) != len(y) for row in z):
                        raise ValueError("table")
                    arcs[name, pin, src].append((edge, x, y, z))
    return caps, arcs


def interpolate(table, slew, load):
    _, x, y, z = table

    def bracket(grid, v):
        if not grid[0] <= v <= grid[-1]:
            raise ValueError("outside table")
        i = max(0, bisect_left(grid, v) - 1)
        return i, (v - grid[i]) / (grid[i + 1] - grid[i])

    i, a = bracket(x, slew)
    j, b = bracket(y, load)
    return sum(
        z[i + di][j + dj] * u * v
        for di, u in enumerate((1 - a, a))
        for dj, v in enumerate((1 - b, b))
    )


def screen(net, db, external):
    caps, arcs = db
    loads = Counter()
    roots = set()
    drivers = {}
    for port in net["ports"].values():
        if port["direction"] == "input":
            roots.update(port["bits"])
        else:
            for bit in port["bits"]:
                loads[bit] += external
    for cell in net["cells"].values():
        name = cell["type"]
        if name == "$scopeinfo":
            continue
        inputs = {}
        for pin, bits in cell["connections"].items():
            if not bits:
                continue
            (bit,) = bits
            if (name, pin) in caps:
                loads[bit] += caps[name, pin]
                inputs[pin] = bit
            else:
                if bit in drivers:
                    raise ValueError("driver")
                drivers[bit] = (name, pin, inputs)
    over = Counter()
    limits = {}
    for bit, (name, out, inputs) in drivers.items():
        if not loads[bit]:
            continue
        srcs = ["CK"] if name == "DFF_X1" else inputs
        limit = min(min(t[2][-1] for t in arcs[name, out, src]) for src in srcs)
        limits[bit] = limit
        if loads[bit] > limit:
            over[name] += 1

    failures = []

    @cache
    def delay(bit):
        if bit in roots or bit in ("0", "1"):
            return 0
        name, out, inputs = drivers[bit]
        if loads[bit] > limits[bit]:
            failures.append(dict(cell=name, load_ff=loads[bit], limit_ff=limits[bit]))
            raise ValueError("outside table")
        if name == "DFF_X1":
            return 0
        return max(
            delay(parent) + interpolate(t, 0.04, loads[bit])
            for src, parent in inputs.items()
            for t in arcs[name, out, src]
        )

    try:
        ps = delay(net["ports"]["in_ready"]["bits"][0]) * 1000
    except ValueError as exc:
        if str(exc) != "outside table":
            raise
        ps = None
    worst = max(limits, key=lambda bit: loads[bit] / limits[bit])
    return dict(
        load_ff=external,
        drivers=len(limits),
        over=dict(over),
        worst_cell=drivers[worst][0],
        worst_ff=loads[worst],
        limit_ff=limits[worst],
        ready_ps=ps,
        first_overloaded_ready_driver=failures[0] if failures else None,
    )


def run(lib, folder=None):
    ref = json.loads((ROOT / "forward.json").read_text())["mapping"]
    areas = library(lib)
    db = tables(lib, {"AND2_X1"}.union(*(x["cells"] for x in ref)))
    knot = next(t for t in db[1]["AND2_X1", "ZN", "A1"] if t[0] == "fall")
    if abs(interpolate(knot, 0.0409838, 7.572170) - 0.0538394) > 1e-12:
        raise ArithmeticError("reference")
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
            counts = Counter(c["type"] for c in net["cells"].values())
            counts.pop("$scopeinfo", None)
            if counts != ref[i]["cells"]:
                raise ArithmeticError("counts")
            rows.extend(dict(r=r, **screen(net, db, load)) for load in (2, 10))
    return rows


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
