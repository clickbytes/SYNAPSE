"""Reproduce summary and audit raw matched receipts from the root."""

import json
import statistics as stat
import sys
from pathlib import Path
from collections import defaultdict

from benchmarks.paired import dump, require
from simulations.reference import BASE, evaluate


def summarize(group):
    require(len(group) == 9 and all(v > 0 for v in group), "sample count")
    return dict(
        value=stat.median(group), lo=min(group), hi=max(group), sd=stat.stdev(group)
    )


def primitives():
    cpu, gpu = [], []
    groups = defaultdict(dict)
    for r in map(json.loads, (BASE / "hierarchy.jsonl").read_text().splitlines()):
        k = tuple(r[t] for t in ("op", "cpu", "threads", "bytes"))
        require(r["sample"] not in groups[k], "duplicate")
        groups[k][r["sample"]] = (
            r["ns"] / r["hops"] if r["hops"] else r["useful_bytes"] / r["ns"]
        )
    expected = {
        (op, c, 1, 2**p)
        for op in ("chase", "read")
        for c in (2, 12)
        for p in range(12, 29)
    }
    expected.update(("scale", 0, t, 2**26) for t in (1, 2, 4, 6))
    require(groups.keys() == expected, "CPU grid")
    for (op, c, t, b), g in groups.items():
        require(set(g) == set(range(1, 10)), "CPU trials")
        cpu.append(
            dict(op=op, cpu=c, threads=t, bytes=b, **summarize(list(g.values())))
        )
    groups.clear()
    for r in map(json.loads, (BASE / "device.jsonl").read_text().splitlines()):
        op = r["op"]
        require(r["checked"] and r["sample"] not in groups[op], "GPU check")
        groups[op][r["sample"]] = r
    require(
        set(groups)
        == {"chase_256KiB", "chase_64MiB", "d2d", "h2d", "d2h", "launch", "sgemm"},
        "GPU grid",
    )
    for op, g in groups.items():
        require(set(g) == set(range(1, 10)), "GPU trials")
        vals = []
        for r in g.values():
            ms = r["ms"]
            if r["hops"]:
                v, u = ms * 1e6 / r["hops"], "ns/hop"
            elif op == "launch":
                v, u = ms * 1000, "us"
            elif op == "sgemm":
                v, u = r["flops"] / ms / 1e9, "TFLOP/s"
            else:
                v, u = r["useful_bytes"] / ms / 1e6, "GB/s"
            vals.append(v)
        gpu.append(
            dict(
                op=op,
                unit=u,
                host_ms=stat.median(x["host_ms"] for x in g.values()),
                **summarize(vals),
            )
        )
    return cpu, gpu


def main(root):
    data = evaluate(root, "test")
    cpu, gpu = primitives()
    passed = not data["excluded"] and all(
        e["passed"] for e in data["errors"] if e["split"] != "train"
    )
    data.update(
        cpu=cpu,
        gpu=gpu,
        model_label="CALIBRATED_SIMULATION" if passed else "SPECULATIVE",
        notes="Fixed replay only. Rates are DERIVED from synchronized MEASURED durations. "
        "Model errors use phase time. A1 is SPECULATIVE. No power or quality equivalence established.",
    )
    dump(BASE / "summary.json", data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
