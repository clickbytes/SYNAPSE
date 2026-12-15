"""Reproduce the retrospective Q-0032 decomposition of paired kernel traces."""

import hashlib
import json
from pathlib import Path
from statistics import median

TERMS = ("compute", "memory", "intersection", "gap", "envelope")
PAIR_MODES = {f"{kind}_{order}" for kind in ("common", "serial") for order in ("cm", "mc")}


def intervals(kernels):
    compute, memory = (kernels[kind] for kind in ("compute", "memory"))
    cs, ce = compute["start_ns"], compute["end_ns"]
    ms, me = memory["start_ns"], memory["end_ns"]
    if not (cs < ce and ms < me):
        raise ValueError("Kernel span must be positive")
    separation = max(cs, ms) - min(ce, me)
    span = max(ce, me) - min(cs, ms)
    terms = dict(zip(TERMS, (ce - cs, me - ms, max(0, -separation), max(0, separation), span)))
    check_identity(terms)
    return terms


def check_identity(values):
    if values["envelope"] != values["compute"] + values["memory"] - values["intersection"] + values["gap"]:
        raise ValueError("Trace envelope identity failed")


def read_capture(path):
    raw = path.read_bytes()
    measured = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["warmup"] or row["mode"] not in PAIR_MODES:
            continue
        key = (row["iteration"], row["mode"])
        if key in measured:
            raise ValueError(f"{path}: duplicate {key}")
        values = intervals(row["kernels"])
        if values["intersection"] != row["overlap_ns"]:
            raise ValueError(f"{path}: reported overlap differs for {key}")
        if row["mode"].startswith("serial") and values["intersection"]:
            raise ValueError(f"{path}: serial kernels overlap for {key}")
        measured[key] = values
    result = []
    rounds = sorted({iteration for iteration, _ in measured})
    if len(rounds) != 5 or len(measured) != 20:
        raise ValueError(f"{path}: expected five complete scored rounds")
    for iteration in rounds:
        for order in ("cm", "mc"):
            common = measured[iteration, f"common_{order}"]
            serial = measured[iteration, f"serial_{order}"]
            delta = {term: common[term] - serial[term] for term in TERMS}
            check_identity(delta)
            result.append(dict(iteration=iteration, order=order, common=common, serial=serial, delta=delta))
    return dict(sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), pairs=result)


def describe(pairs):
    deltas = [pair["delta"] for pair in pairs]
    slower = [delta for delta in deltas if delta["envelope"] > 0]
    return {
        "pairs": len(deltas),
        "positive_envelope_delta": len(slower),
        "positive_with_compute_growth_above_absolute_memory_change": sum(
            delta["compute"] > abs(delta["memory"]) for delta in slower
        ),
        "median_delta_ns": {term: median(delta[term] for delta in deltas) for term in TERMS},
    }


def summarize(root):
    groups = {}
    captures = {}
    for sweep in (0, 1):
        for order in (0, 1, 2, 3):
            name = f"q0020/sweep-{sweep}-order-{order}-profiled.trace.jsonl"
            group = f"q0020-order-{'1' if order == 1 else 'other'}"
            captures[name] = read_capture(root / name)
            groups.setdefault(group, []).extend(captures[name]["pairs"])
    for connections in (1, 8):
        for primer in (0, 1):
            for scored in (0, 1):
                name = f"q0026/profiled-n{connections}-p{primer}-s{scored}.trace.jsonl"
                group = f"q0026-{connections}-{'match' if primer == scored else 'mismatch'}"
                captures[name] = read_capture(root / name)
                groups.setdefault(group, []).extend(captures[name]["pairs"])
    return {"schema": "synapse-phase-trace-envelope/0.1",
            "groups": {name: describe(pairs) for name, pairs in groups.items()},
            "captures": captures}


if __name__ == "__main__":
    print(json.dumps(summarize(Path("experiments/phase-control")), indent=2))
