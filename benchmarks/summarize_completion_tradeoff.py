"""Reproduce the Q-0034 paired CUDA event completion comparison."""

import json
from collections import defaultdict
from itertools import product
from statistics import median
from zipfile import ZipFile

from benchmarks.summarize_phase_primers import finite_positive
from benchmarks.summarize_phase_shape import CONFIGS, MIB, ROUNDS

TOLERANCES_US = (0, 2, 5)
OFFSETS = ("compute", "memory", "pair")


def paired_offsets(data, compute_key, memory_key):
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        if not row["correct"]:
            raise ValueError("Invalid operator output")
        kind, _, order = row["mode"].partition("_")
        if row["warmup"] or kind not in ("serial", "common"):
            continue
        key = (order, row["iteration"], kind)
        values = tuple(row[name] for name in (compute_key, memory_key, "device_envelope_ms"))
        if key in rows or not all(finite_positive(value) for value in values):
            raise ValueError(f"Invalid event record {key}")
        rows[key] = values
    expected = {(order, round_number, kind) for order in ("cm", "mc")
                for round_number in range(3, 8) for kind in ("serial", "common")}
    if set(rows) != expected:
        raise ValueError("Expected five paired comparisons per order")
    offsets = {}
    for order in ("cm", "mc"):
        paired = [tuple(1000 * (common - serial) for common, serial in zip(
                  rows[order, round_number, "common"], rows[order, round_number, "serial"]))
                  for round_number in range(3, 8)]
        offsets[order] = dict(zip(OFFSETS, map(median, zip(*paired))))
    return offsets


def classify(rows, tolerance):
    faster = [row for row in rows if row["deltas_us"]["pair"] < -tolerance]
    return {
        "comparisons": len(rows),
        "faster_pair": len(faster),
        "faster_pair_preserving_both": sum(
            max(row["deltas_us"][role] for role in ("compute", "memory")) <= tolerance for row in faster),
        "faster_pair_delaying_serial_first": sum(
            row["deltas_us"]["compute" if row["order"] == "cm" else "memory"] > tolerance for row in faster),
        "faster_pair_delaying_either": sum(
            max(row["deltas_us"][role] for role in ("compute", "memory")) > tolerance for row in faster),
    }


def summarize(root):
    groups = defaultdict(list)
    processes = []
    inputs = {
        "q0028": ("compute_completion_ms", "memory_completion_ms", product(range(3), ROUNDS, MIB, CONFIGS)),
        "q0031": ("gemm_completion_ms", "stream_completion_ms", product(
            range(4), (512, 1024), (1, 8), ("other", "own"))),
    }
    for dataset, (first, second, factors) in inputs.items():
        number = int(dataset[1:])
        with ZipFile(root / dataset / "raw-timing.zip") as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"{dataset}: duplicate archive entries")
            for run, *cell in factors:
                stem = "-".join(map(str, (f"q{number}", run, *cell)))
                name = stem + ".out"
                for order, deltas in paired_offsets(archive.read(name), first, second).items():
                    row = dict(dataset=dataset, process=name, cell=cell, order=order, deltas_us=deltas)
                    processes.append(row)
                    groups[(dataset, *cell, order)].append(row)
    return {
        "schema": "synapse-phase-completion-tradeoff/0.1",
        "comparison": "paired common minus same-order serial device event offset in microseconds",
        "overall": {dataset: {str(tol): classify([r for r in processes if r["dataset"] == dataset], tol)
                              for tol in TOLERANCES_US} for dataset in ("q0028", "q0031")},
        "cells": [{"key": key, "tolerances_us": {str(tol): classify(rows, tol) for tol in TOLERANCES_US}}
                  for key, rows in sorted(groups.items())],
        "processes": processes,
    }
