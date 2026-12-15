"""Bound the storage portion of FP32 stack engines with the pinned cell library."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from simulations.cell_area import LOGIC, SHA, library, mapped

SOURCE = LOGIC / "result_stack.v"
ROOT = Path("experiments/positions")
MODES = ("single", "parity", "dual")


def invoke(path, script, negative=False):
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not tool:
        raise RuntimeError("Yosys required")
    r = subprocess.run(
        [tool, "-Q", "-T", "-p", script],
        cwd=path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if negative:
        if r.returncode == 0 or "proof did fail" not in r.stderr:
            raise ArithmeticError("mutation not detected: " + r.stderr[-512:])
    elif r.returncode:
        raise RuntimeError(r.stderr[-900:] + r.stdout[-700:])
    return r.stdout


def prove(path, source):
    command = "read_verilog -DPROOF design.v; chparam -set MODE {} monitor; prep -top monitor -flatten; memory_map; opt; sat -seq 2 -prove-skip 1 -prove violation 0 -verify"
    rtl = path / "design.v"
    rtl.write_text(source)
    for i, mode in enumerate(MODES):
        if "SUCCESS!" not in invoke(path, command.format(i)):
            raise ValueError("unverified " + mode)
    rtl.write_text(source.replace("<= single_value;", "<= ~single_value;"))
    invoke(path, command.format(0), negative=True)
    rtl.write_text(source)
    return dict(
        words=4, bits=4, verified=list(MODES), inverted_shared_word_rejected=True
    )


def account(stats, areas, words):
    cells = dict(stats["num_cells_by_type"])
    metadata = cells.pop("$scopeinfo", 0)
    if sum(cells.values()) + metadata != stats["num_cells"] or stats["num_memories"]:
        raise ArithmeticError("incomplete mapping")
    total = sum(areas[k] * v for k, v in cells.items())
    flops = sum(q for k, q in cells.items() if k.startswith("DFF"))
    if flops != words * 32:
        raise ArithmeticError(("payload bits", flops, words * 32))
    if abs(total - Decimal(str(stats["area"]))) > Decimal("0.00001"):
        raise ArithmeticError("area sum")
    return dict(words=words, bits=flops, cells=cells, area=float(total))


def cost(rows, study):
    results = []
    for p in study["comparison"]["points"]:
        if p["issue"] != 2 or p["adder"] != 4:
            continue
        w = p["words"]
        for order in ("forward", "balanced"):
            service = {mode: p[mode][order]["cycles"] for mode in MODES}
            areas = {m: rows[m][str(w)]["area"] for m in MODES}
            products = {m: service[m] * areas[m] for m in MODES}
            ratio = {m: products[m] / products["single"] for m in MODES}
            results.append(
                dict(
                    words=w,
                    order=order,
                    cycles=service,
                    cycle_area=products,
                    min_clock_ratio=ratio,
                    parity_strict=products["parity"] < products["single"],
                )
            )
    if len(results) != 4 or {r["words"] for r in results} != {48, 224}:
        raise ValueError("missing matched budgets")
    return results


def run(lib):
    areas = library(lib)
    reference = mapped(lib, areas, "reference")
    source = SOURCE.read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(lib, path / "cells.lib")
        proof = prove(path, source)
        print("Control and mutation checks passed", file=sys.stderr, flush=True)
        rows = {m: {} for m in MODES}
        for words in (48, 224):
            for i, mode in enumerate(MODES):
                invoke(
                    path,
                    f"read_verilog design.v; chparam -set WORDS {words} -set MODE {i} result_stack; synth -flatten -top result_stack -noabc; dfflibmap -liberty cells.lib; abc -liberty cells.lib; tee -o result.json stat -json -liberty cells.lib",
                )
                d = json.loads((path / "result.json").read_text())
                if d["creator"].split(" (")[0] != reference["version"]:
                    raise ValueError("version drift")
                r = account(d["modules"]["\\result_stack"], areas, words)
                rows[mode][str(words)] = r
                print(words, mode, r["area"], file=sys.stderr, flush=True)
    return dict(
        library=SHA,
        source=sha256(source.encode()).hexdigest(),
        reference=reference,
        proof=proof,
        rows=rows,
        comparisons=cost(rows, json.loads((ROOT / "writeback.json").read_text())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("liberty", type=Path)
    opt = p.parse_args()
    print(json.dumps(run(opt.liberty), indent=2))
