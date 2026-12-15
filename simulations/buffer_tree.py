"""Insert explicit register-map buffer trees and contract them for verification."""

from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import sys
from simulations.load_screen import screen, tables
from simulations.cell_area import ROOT, library, mapped


def pins(net, caps):
    sinks = defaultdict(list)
    drivers = set()
    for name, c in net["cells"].items():
        if c["type"] == "$scopeinfo":
            continue
        for pin, bits in c["connections"].items():
            if bits:
                (bit,) = bits
                if (c["type"], pin) in caps:
                    sinks[bit].append((name, pin))
                else:
                    drivers.add(bit)
    return sinks, drivers


def insert(net, caps, *, packed=False):
    sinks, drivers = pins(net, caps)
    out = deepcopy(net)
    cells = out["cells"]
    serial = max(x for x in set(sinks) | drivers if isinstance(x, int))

    def tree(src, group):
        nonlocal serial
        serial += 1
        bit = serial
        cells[f"tree_{bit}"] = dict(type="BUF_X1", connections={"A": [src], "Z": [bit]})
        if len(group) <= 8:
            for name, pin in group:
                cells[name]["connections"][pin] = [bit]
            return (f"tree_{bit}", "A")
        else:
            for i in range(8):
                tree(bit, group[i * len(group) // 8 : (i + 1) * len(group) // 8])

    for bit, group in sinks.items():
        if bit in drivers and len(group) > 8:
            if packed:
                while len(group) > 8:
                    group = [
                        tree(bit, group[i : i + 8]) for i in range(0, len(group), 8)
                    ]
            tree(bit, group)
    return out


def check(net, out, caps):
    cells = out["cells"]
    if net["ports"] != out["ports"]:
        raise ArithmeticError("ports")
    added = cells.keys() - net["cells"].keys()
    parents = {}
    for name in added:
        c = cells[name]
        if c["type"] != "BUF_X1":
            raise ArithmeticError("buffer type")
        parents[c["connections"]["Z"][0]] = c["connections"]["A"][0]
    sinks, drivers = pins(out, caps)
    orig, roots = pins(net, caps)
    if len(parents) != len(added) or parents.keys() & (roots | orig.keys()):
        raise ArithmeticError("alias")
    fanout = max(len(sinks[x]) for x in drivers)
    if fanout > 8:
        raise ArithmeticError("fanout")
    seen = set()
    depth = 0
    for name, c in net["cells"].items():
        actual = cells[name]
        if (
            actual["type"] != c["type"]
            or actual["connections"].keys() != c["connections"].keys()
        ):
            raise ArithmeticError("cell")
        for pin, bits in c["connections"].items():
            current = actual["connections"][pin]
            if bits == current:
                continue
            if (c["type"], pin) not in caps:
                raise ArithmeticError("output")
            (x,) = current
            path = set()
            while x in parents:
                if x in path:
                    raise ArithmeticError("cycle")
                path.add(x)
                x = parents[x]
            if [x] != bits:
                raise ArithmeticError("contracted pin")
            seen.update(path)
            depth = max(depth, len(path))
    if seen != parents.keys():
        raise ArithmeticError("unreachable")
    return dict(buffers=len(added), max_fanout=fanout, levels=depth)


def run(lib, folder=None):
    ref = json.loads((ROOT / "forward.json").read_text())["mapping"]
    baseline = json.loads((ROOT / "load-screen.json").read_text())
    areas = library(lib)
    db = tables(lib, {"BUF_X1"}.union(*(x["cells"] for x in ref)))
    if areas["BUF_X1"] != Decimal("0.798"):
        raise ValueError("library")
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
            if (
                counts != ref[i]["cells"]
                or [dict(r=r, **screen(net, db, load)) for load in (2, 10)]
                != baseline[2 * i : 2 * i + 2]
            ):
                raise ArithmeticError("control")
            out = insert(net, db[0])
            stats = check(net, out, db[0])
            area = Decimal(str(ref[i]["area"])) + stats["buffers"] * areas["BUF_X1"]
            rows.append(
                dict(
                    r=r,
                    **stats,
                    area=float(area),
                    loads=[screen(out, db, load) for load in (2, 10)],
                )
            )
            del net, out
    a, b = [row["area"] for row in rows]
    ratios = [
        x * a / (y * b)
        for _, _, _, x, y in json.loads((ROOT / "phase-margin.json").read_text())[
            "rows"
        ]
    ]
    return dict(
        rows=rows, wins=sum(q > 1 for q in ratios), relative=[min(ratios), max(ratios)]
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
