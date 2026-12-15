"""Summarize the preregistered Q21 primer intervention from retained JSONL."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from benchmarks.verify_captured_run import _decode_json

MODES = ("compute", "memory", "serial_cm", "serial_mc", "dependency_cm", "dependency_mc", "common_cm", "common_mc")
PRIMERS = ("none", "compute", "memory", "serial_cm", "dependency_cm", "common_cm", "common_mc")
FIXED = ("device_ordinal", "pci", "sm", "runtime_version", "driver_version", "compute_blocks",
         "compute_threads", "rounds", "memory_blocks", "memory_threads", "memory_words")


def finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def summarize(directory):
    directory = Path(directory)
    processes, identity, checksums = [], None, {"compute": None, "memory": None}
    for sweep in range(3):
        for primer in PRIMERS:
            for block in (1, 3):
                stem = f"sweep-{sweep}-primer-{primer}-order-{block}"
                choices = [directory / (stem + ext) for ext in (".out", ".jsonl") if (directory / (stem + ext)).is_file()]
                if len(choices) != 1:
                    raise ValueError(f"{stem}: missing or ambiguous output")
                path = choices[0]
                raw = path.read_bytes()
                lines = raw.splitlines()
                if len(lines) != 56 + (primer != "none"):
                    raise ValueError(f"{stem}: incomplete output")
                records = [_decode_json(line, stem) for line in lines]
                if not all(isinstance(row, dict) for row in records):
                    raise ValueError(f"{stem}: malformed output")
                sidecar = directory / (stem + ".json")
                exit_status = "unverified"
                if sidecar.exists():
                    metadata = _decode_json(sidecar.read_bytes(), "process receipt")
                    if not isinstance(metadata, dict) or type(metadata.get("returncode")) is not int or metadata["returncode"] != 0:
                        raise ValueError(f"{stem}: process did not return success")
                    exit_status = "reported_zero"
                offset = 0 if primer == "none" else 1
                names = [MODES[7 - ((j + (4 if block >= 2 else 0)) % 8)] for j in range(8)]
                measured = {}
                for i, row in enumerate(records):
                    is_primer = offset and i == 0
                    j = i - offset
                    mode = primer if is_primer else names[j % 8]
                    expected = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": block,
                                "order_index": 0 if is_primer else j % 8 + 1,
                                "iteration": 0 if is_primer else j // 8 + 1,
                                "warmup": True if is_primer else j // 8 < 2,
                                "trace_only": False, "correct": True, "device_ordinal": 0,
                                "compute_blocks": 24, "compute_threads": 128, "rounds": 200000,
                                "memory_blocks": 96, "memory_threads": 256, "memory_words": 16777216}
                    if any(type(row.get(key)) is not type(value) or row.get(key) != value for key, value in expected.items()):
                        raise ValueError(f"{stem}: row {i + 1} has invalid order, work or correctness")
                    ident = tuple(row.get(key) for key in FIXED)
                    if (not all(isinstance(v, str) and v for v in ident[1:3]) or
                            any(type(v) is not int or v <= 0 for v in ident[3:5])):
                        raise ValueError(f"{stem}: invalid identity")
                    if identity is not None and ident != identity:
                        raise ValueError("device identity or work differs")
                    identity = ident
                    envelope = row.get("device_envelope_ms")
                    if not finite_positive(envelope) or type(row.get("host_ns")) is not int or row["host_ns"] <= 0:
                        raise ValueError(f"{stem}: invalid timing")
                    for role in ("compute", "memory"):
                        active = mode != ("memory" if role == "compute" else "compute")
                        completion, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
                        if active:
                            if (not finite_positive(completion) or completion > envelope + 0.001 or
                                    not isinstance(checksum, str) or not checksum.isascii() or not checksum.isdigit()):
                                raise ValueError(f"{stem}: invalid {role} output")
                            if checksums[role] is not None and checksums[role] != checksum:
                                raise ValueError(f"{stem}: {role} checksum mismatch")
                            checksums[role] = checksum
                        elif completion is not None or checksum is not None:
                            raise ValueError(f"{stem}: unexpected inactive {role} output")
                    if not is_primer and not row["warmup"]:
                        measured[(row["iteration"], mode)] = envelope
                ratios = {}
                for direction in ("cm", "mc"):
                    values = [measured[(n, "common_" + direction)] / measured[(n, "serial_" + direction)]
                              for n in range(3, 8)]
                    if not all(finite_positive(v) for v in values):
                        raise ValueError(f"{stem}: unrepresentable ratio")
                    ratios[direction] = median(values)
                classification = "faster" if all(v < 0.95 for v in ratios.values()) else (
                    "slower" if all(v > 1.05 for v in ratios.values()) else "mixed")
                processes.append({"sweep": sweep, "primer": primer, "block": block,
                                  "ratios": ratios, "classification": classification,
                                  "stdout_sha256": hashlib.sha256(raw).hexdigest(), "exit_status": exit_status})
    cells = []
    for primer in PRIMERS:
        for block in (1, 3):
            group = [p for p in processes if p["primer"] == primer and p["block"] == block]
            counts = {name: sum(p["classification"] == name for p in group) for name in ("faster", "slower", "mixed")}
            cells.append({"primer": primer, "block": block, "counts": counts,
                          "faster_at_least_two": counts["faster"] >= 2, "slower_at_least_two": counts["slower"] >= 2})
    cell = {(v["primer"], v["block"]): v for v in cells}
    predictions = {"none_order_1_slower": cell[("none", 1)]["slower_at_least_two"],
                   "none_order_3_faster": cell[("none", 3)]["faster_at_least_two"],
                   "compute_order_1_faster": cell[("compute", 1)]["faster_at_least_two"],
                   "serial_cm_order_1_faster": cell[("serial_cm", 1)]["faster_at_least_two"],
                   "common_cm_order_3_slower": cell[("common_cm", 3)]["slower_at_least_two"],
                   "common_mc_order_3_slower": cell[("common_mc", 3)]["slower_at_least_two"]}
    return {"schema": "synapse-phase-primer-summary/0.1", "status": "complete", "identity": dict(zip(FIXED, identity)),
            "checksums": checksums, "processes": processes, "cells": cells, "predictions": predictions,
            "limitations": ["Median of five within-round common/serial device-envelope ratios; primer excluded.",
                            "Missing process receipts leave exit status unverified; correctness is reported by the collector.",
                            "This summary does not establish a driver or hardware mechanism."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(json.dumps({"status": "incomplete", "reason": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
