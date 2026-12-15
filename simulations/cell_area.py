"""Bound the area of register-based P1 components in one pinned library."""

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

SHA = "8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1"
ROOT = Path("experiments/phase2")
LOGIC = Path(__file__).with_name("logic")


def library(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("library digest")
    parts = re.split(r"^\s*cell\s*\((\w+)\)\s*\{", data.decode(), flags=re.M)
    result = {}
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        (value,) = re.findall(r"^\s*area\s*:\s*([0-9.]+)", body, re.M)
        result[name] = Decimal(value)
    return result


def forward_source(r, b, *, ablate=False, ingress=False):
    if ingress:
        if not ablate:
            raise ValueError("ingress requires non-turnover R8")
        core = forward_source(r, b, ablate=True).replace(
            "module forward #", "module backend #"
        )
        return core + "\n" + (LOGIC / "ingress.v").read_text()
    if ablate and r != 8:
        raise ValueError("ablation geometry")
    if (r, b) not in ((4, 128), (8, 64)):
        raise ValueError("forward geometry")
    names = (
        "vector_store",
        "compact" if r == 8 else "row_control",
        "stage_enable",
        "joined",
        "packed_store",
        "forward",
    )
    return ("`define TURNOVER\n" if r == 8 and not ablate else "") + "\n".join(
        (LOGIC / (name + ".v")).read_text() for name in names
    )


def mapped(
    lib,
    areas,
    top,
    r=0,
    b=0,
    *,
    compact=False,
    turnover=False,
    netlist=None,
    ablate=False,
    ingress=False,
):
    if (ablate or ingress) and top != "forward":
        raise ValueError("ablation top")
    if turnover and not compact:
        raise ValueError("turnover geometry")
    if compact and (top, r, b) != ("joined", 8, 64):
        raise ValueError("compact geometry")
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    source = "module reference(input a,b,output y);assign y=a&b;endmodule"
    params = ""
    if r:
        names = (
            (
                "vector_store",
                "compact" if compact else "row_control",
                "stage_enable",
                "joined",
            )
            if b
            else ("packed_store",)
        )
        source = "\n".join((LOGIC / (name + ".v")).read_text() for name in names)
        if top == "forward":
            source = forward_source(r, b, ablate=ablate, ingress=ingress)
        if turnover:
            source = "`define TURNOVER\n" + source
        params = f"chparam -set R {r} " + (f"-set B {b} " if b else "") + top + ";"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(lib, path / "cells.lib")
        (path / "design.v").write_text(source)
        script = f"read_verilog design.v; {params} synth -flatten -top {top} -noabc; dfflibmap -liberty cells.lib; abc -liberty cells.lib; tee -o result.json stat -json -liberty cells.lib"
        if netlist is not None:
            script += "; write_json net.json"
        p = subprocess.run(
            [tool, "-q", "-p", script], cwd=path, capture_output=True, timeout=300
        )
        if p.returncode:
            raise RuntimeError(p.stderr[-800:])
        if netlist is not None:
            shutil.copyfile(path / "net.json", netlist)
        report = json.loads((path / "result.json").read_text())
    if report["creator"].split(" (")[0] != "Yosys 0.71":
        raise ValueError("unregistered Yosys version")
    stats = report["modules"]["\\" + top]
    cells = stats["num_cells_by_type"]
    metadata = cells.pop("$scopeinfo", 0)
    if sum(cells.values()) + metadata != stats["num_cells"] or stats["num_memories"]:
        raise ArithmeticError("coverage")
    area = sum(areas[name] * qty for name, qty in cells.items())
    if abs(area - Decimal(str(stats["area"]))) > Decimal("0.00001"):
        raise ArithmeticError("area")
    if top == "reference" and (cells != {"AND2_X1": 1} or area != Decimal("1.064")):
        raise ArithmeticError("reference")
    if (
        top == "packed_store"
        and sum(q for k, q in cells.items() if k.startswith("DFF")) != 2 * r * 1680
    ):
        raise ArithmeticError("payload")
    return dict(cells=cells, area=float(area), version=report["creator"].split(" (")[0])


def run(lib):
    areas = library(lib)
    reference = mapped(lib, areas, "reference")
    rows = []
    for r, b in ((4, 128), (8, 64)):
        control = mapped(lib, areas, "joined", r, b)
        store = mapped(lib, areas, "packed_store", r)
        rows.append(
            dict(
                r=r,
                b=b,
                joined=control,
                packed=store,
                total=control["area"] + store["area"],
            )
        )
    a, b = [row["total"] for row in rows]
    ranks = json.loads((ROOT / "rank.json").read_text())
    pairs = [
        p for x in ranks["rows"] if x["bus"] == 128 and x["stalled"] for p in x["pairs"]
    ]
    if len(pairs) != 114 or any(x <= y for x, y in pairs):
        raise ValueError("rank")
    parity = [(y * b - x * a) / (x - y) for x, y in pairs]
    ratios = [x * a / (y * b) for x, y in pairs]
    return dict(
        sha=SHA,
        reference=reference,
        rows=rows,
        area_growth=b / a - 1,
        relative_efficiency=[min(ratios), max(ratios)],
        common_area=[min(parity), max(parity)],
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
