"""Offline summaries of the Q22 first-worker and Q25 worker-order grids."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from benchmarks.summarize_phase_primers import FIXED, MODES, finite_positive
from benchmarks.verify_captured_run import _decode_json


def summarize(directory, design):
    directory = Path(directory)
    if design not in ("first", "role"):
        raise ValueError("unknown design")
    if design == "first":
        cells = [(policy, primer, stream) for policy in ("lazy", "eager")
                 for primer in ("compute", "memory", "none")
                 for stream in (("own",) if primer == "none" else ("own", "swap"))]
    else:
        cells = [(c, w, stream) for c in (0, 1) for w in (0, 1) for stream in ("own", "swap")]
    processes, identity = [], None
    checksums = {"compute": None, "memory": None}
    names = [MODES[7 - ((j + 4) % 8)] for j in range(8)]
    for cell in cells:
        for sweep in range(4):
            if design == "first":
                policy, primer, stream = cell
                stem = f"sweep-{sweep}-{policy}-{primer}-{stream}"
            else:
                c, w, stream = cell
                policy, primer = "eager", "compute"
                stem = f"sweep-{sweep}-c{c}-w{w}-{stream}"
            raw = (directory / (stem + ".out")).read_bytes()
            receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
            stderr = (directory / (stem + ".err")).read_text(encoding="utf-8")
            if (not isinstance(receipt, dict) or type(receipt.get("returncode")) is not int
                    or receipt["returncode"] != 0):
                raise ValueError(f"{stem}: missing successful process status")
            policies = re.findall(r"(?m)^module_loading=(LAZY|EAGER)\s*$", stderr)
            if policies != [policy.upper()]:
                raise ValueError(f"{stem}: effective module policy mismatch")
            argv = receipt.get("argv")
            if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
                raise ValueError(f"{stem}: invalid process argv")
            if (argv.count("--block") != 1 or argv[argv.index("--block") + 1:argv.index("--block") + 2] != ["3"]
                    or ("--swap-prime-stream" in argv) != (stream == "swap")
                    or argv.count("--swap-prime-stream") > 1
                    or argv.count("--prime") != (primer != "none")
                    or (primer != "none" and argv[argv.index("--prime") + 1:argv.index("--prime") + 2] != [primer])):
                raise ValueError(f"{stem}: process argv does not bind treatment")
            if design == "role" and (argv.count("--reverse-worker-creation") != c or
                                     argv.count("--reverse-primer-waits") != w):
                raise ValueError(f"{stem}: worker-order flags mismatch")
            lines = raw.splitlines()
            offset = int(primer != "none")
            if len(lines) != 56 + offset or any(not line.strip() for line in lines):
                raise ValueError(f"{stem}: incomplete JSONL")
            measured = {}
            for i, line in enumerate(lines):
                row = _decode_json(line, stem)
                if not isinstance(row, dict):
                    raise ValueError(f"{stem}: invalid JSONL")
                is_primer = offset and i == 0
                j = i - offset
                mode = primer if is_primer else names[j % 8]
                expected = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": 3,
                            "order_index": 0 if is_primer else j % 8 + 1,
                            "iteration": 0 if is_primer else j // 8 + 1,
                            "warmup": True if is_primer else j // 8 < 2,
                            "trace_only": False, "correct": True, "device_ordinal": 0,
                            "compute_blocks": 24, "compute_threads": 128, "rounds": 200000,
                            "memory_blocks": 96, "memory_threads": 256, "memory_words": 16777216}
                if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"{stem}: invalid metadata or correctness at row {i + 1}")
                ident = tuple(row.get(k) for k in FIXED)
                if (not all(isinstance(v, str) and v for v in ident[1:3]) or
                        any(type(v) is not int or v <= 0 for v in ident[3:5])):
                    raise ValueError(f"{stem}: invalid device identity")
                if identity is not None and ident != identity:
                    raise ValueError(f"{stem}: identity or work differs")
                identity = ident
                envelope = row.get("device_envelope_ms")
                if not finite_positive(envelope) or type(row.get("host_ns")) is not int or row["host_ns"] <= 0:
                    raise ValueError(f"{stem}: invalid timing")
                for role in ("compute", "memory"):
                    active = mode != ("memory" if role == "compute" else "compute")
                    duration, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
                    if active:
                        if (not finite_positive(duration) or duration > envelope + 0.001 or
                                not isinstance(checksum, str) or not checksum.isascii() or not checksum.isdigit()):
                            raise ValueError(f"{stem}: invalid {role} result")
                        if checksums[role] is not None and checksums[role] != checksum:
                            raise ValueError(f"{stem}: {role} checksum mismatch")
                        checksums[role] = checksum
                    elif duration is not None or checksum is not None:
                        raise ValueError(f"{stem}: unexpected {role} result")
                if not is_primer and not row["warmup"]:
                    measured[(row["iteration"], mode)] = envelope
            ratios = {}
            for direction in ("cm", "mc"):
                values = [measured[(n, "common_" + direction)] / measured[(n, "serial_" + direction)]
                          for n in range(3, 8)]
                if not all(finite_positive(v) for v in values):
                    raise ValueError(f"{stem}: invalid ratio")
                ratios[direction] = median(values)
            classification = "faster" if all(v < 0.95 for v in ratios.values()) else (
                "slower" if all(v > 1.05 for v in ratios.values()) else "mixed")
            processes.append({"cell": list(cell), "sweep": sweep, "ratios": ratios,
                              "classification": classification, "stdout_sha256": hashlib.sha256(raw).hexdigest()})
    groups = []
    for cell in cells:
        group = [p for p in processes if p["cell"] == list(cell)]
        groups.append({"cell": list(cell), "counts": {x: sum(p["classification"] == x for p in group)
                                                        for x in ("faster", "slower", "mixed")},
                       "ratio_ranges": {d: [min(p["ratios"][d] for p in group), max(p["ratios"][d] for p in group)]
                                        for d in ("cm", "mc")}})
    return {"schema": "synapse-phase-worker-order-summary/0.1", "status": "complete", "design": design,
            "cell_fields": ["policy", "primer", "stream"] if design == "first" else ["creation", "warmup", "stream"],
            "identity": dict(zip(FIXED, identity)), "checksums": checksums, "processes": processes, "cells": groups,
            "limitations": ["Collector correctness and process receipts are self-reported.",
                            "Ratios are descriptive medians of five paired rounds; primer excluded.",
                            "Stream assignment is declared by process arguments, not proven by this summary."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--design", choices=("first", "role"), required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.directory, args.design), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
