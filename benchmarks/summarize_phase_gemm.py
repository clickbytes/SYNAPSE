"""Validate and score the preregistered Q31 GEMM primer-route experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from benchmarks.summarize_phase_primers import finite_positive
from benchmarks.verify_captured_run import _decode_json

MODES = ("gemm", "stream", "serial_cm", "serial_mc", "common_cm", "common_mc")
EXECUTABLE_SHA256 = "bfabc9c8f250d466bec735778d42b441df4d69bbdf411c0739c5bb562572f777"


def score_capture(raw, stem, n, block, route, identity, stream_checksum, compute_kernel=None, primer_kernel=None):
    lines = raw.splitlines()
    if len(lines) != 43 or any(not line.strip() for line in lines):
        raise ValueError(f"{stem}: incomplete JSONL")
    measured = {}
    for i, line in enumerate(lines):
        row = _decode_json(line, stem)
        if not isinstance(row, dict):
            raise ValueError(f"{stem}: invalid record")
        j = i - 1
        operator = compute_kernel if i or primer_kernel is None else primer_kernel
        compute_checksum = "6593691321856" if operator == "recurrence" else str(n ** 3 * 25 // 4)
        rotated = (j % 6 + (3 if block >= 2 else 0)) % 6
        mode = "gemm" if i == 0 else MODES[rotated if block % 2 == 0 else 5 - rotated]
        expected = {"schema": "synapse-phase-gemm-probe/0.1", "mode": mode, "n": n,
                    "prime_route": route, "block": block, "iteration": 0 if i == 0 else j // 6 + 1,
                    "order_index": 0 if i == 0 else j % 6 + 1,
                    "warmup": True if i == 0 else j // 6 < 2, "device_ordinal": 0,
                    "module_loading": "EAGER", "memory_words": 16777216, "correct": True}
        if operator is not None:
            expected["compute_kernel"] = operator
        if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{stem}: invalid metadata or correctness at row {i + 1}")
        ident = tuple(row.get(k) for k in ("pci", "sm", "runtime_version", "driver_version", "cublas_version"))
        if (not all(isinstance(v, str) and v for v in ident[:2]) or
                any(type(v) is not int or v <= 0 for v in ident[2:])):
            raise ValueError(f"{stem}: invalid device or library identity")
        if identity is not None and ident != identity:
            raise ValueError(f"{stem}: identity differs")
        identity = ident
        envelope = row.get("device_envelope_ms")
        if not finite_positive(envelope) or type(row.get("host_ns")) is not int or row["host_ns"] <= 0:
            raise ValueError(f"{stem}: invalid timing")
        for role in ("gemm", "stream"):
            active = mode != ("stream" if role == "gemm" else "gemm")
            duration, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
            if active:
                if (not finite_positive(duration) or duration > envelope + .001 or not isinstance(checksum, str)
                        or not checksum.isascii() or not checksum.isdigit()):
                    raise ValueError(f"{stem}: invalid {role} output")
                if role == "gemm" and checksum != compute_checksum:
                    raise ValueError(f"{stem}: incorrect compute checksum")
                if role == "stream":
                    if stream_checksum is not None and stream_checksum != checksum:
                        raise ValueError(f"{stem}: stream checksum differs")
                    stream_checksum = checksum
            elif duration is not None or checksum is not None:
                raise ValueError(f"{stem}: unexpected {role} output")
        if i and not row["warmup"]:
            measured[(row["iteration"], mode)] = envelope
    ratios = {d: median(measured[(r, "common_" + d)] / measured[(r, "serial_" + d)] for r in range(3, 8))
              for d in ("cm", "mc")}
    if any(not finite_positive(v) for v in ratios.values()):
        raise ValueError(f"{stem}: invalid ratio")
    classification = "faster" if all(v < .95 for v in ratios.values()) else (
        "slower" if all(v > 1.05 for v in ratios.values()) else "mixed")
    solo = {mode: median(measured[(r, mode)] for r in range(3, 8)) for mode in ("gemm", "stream")}
    return identity, stream_checksum, ratios, classification, solo


def summarize(directory):
    directory = Path(directory)
    cells = [(n, connections, route) for n in (512, 1024) for connections in (1, 8) for route in ("other", "own")]
    processes, identity, stream_checksum = [], None, None
    for block in range(4):
        ordered = cells if block < 2 else cells[4:] + cells[:4]
        if block % 2:
            ordered = list(reversed(ordered))
        for position, (n, connections, route) in enumerate(ordered):
            stem = f"q31-{block}-{n}-{connections}-{route}"
            raw = (directory / (stem + ".out")).read_bytes()
            receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
            if not isinstance(receipt, dict):
                raise ValueError(f"{stem}: invalid receipt")
            expected_receipt = {"block": block, "position": position, "n": n, "connections": connections,
                                "route": route, "returncode": 0, "executable_sha256": EXECUTABLE_SHA256}
            if any(type(receipt.get(k)) is not type(v) or receipt.get(k) != v for k, v in expected_receipt.items()):
                raise ValueError(f"{stem}: receipt mismatch")
            env = receipt.get("env")
            expected_env = {"CUDA_MODULE_LOADING": "EAGER", "CUDA_DEVICE_MAX_CONNECTIONS": str(connections),
                            "CUDA_DEVICE_MAX_COPY_CONNECTIONS": None,
                            "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": None, "CUBLAS_WORKSPACE_CONFIG": None}
            if not isinstance(env, dict) or any(k not in env or env[k] != v for k, v in expected_env.items()):
                raise ValueError(f"{stem}: environment mismatch")
            identity, stream_checksum, ratios, classification, _ = score_capture(
                raw, stem, n, block, route, identity, stream_checksum)
            processes.append({"block": block, "position": position, "n": n, "connections": connections,
                              "route": route, "ratios": ratios, "classification": classification,
                              "stdout_sha256": hashlib.sha256(raw).hexdigest()})
    results = []
    for n, connections, route in cells:
        group = [p for p in processes if (p["n"], p["connections"], p["route"]) == (n, connections, route)]
        results.append({"n": n, "connections": connections, "route": route,
                        "counts": {x: sum(p["classification"] == x for p in group) for x in ("faster", "slower", "mixed")},
                        "median_ratio": {d: median(p["ratios"][d] for p in group) for d in ("cm", "mc")}})
    contrasts = []
    for n in (512, 1024):
        for connections in (1, 8):
            # Pair route differences within each block before taking the median.
            differences = {d: [next(p["ratios"][d] for p in processes if (p["n"], p["connections"], p["route"], p["block"]) == (n, connections, "other", b)) -
                               next(p["ratios"][d] for p in processes if (p["n"], p["connections"], p["route"], p["block"]) == (n, connections, "own", b))
                               for b in range(4)] for d in ("cm", "mc")}
            contrasts.append({"n": n, "connections": connections, "other_minus_own_by_block": differences,
                              "median_other_minus_own": {d: median(differences[d]) for d in differences}})
    predictions = {"eight_own_faster": all(r["counts"]["faster"] >= 3 for r in results if r["connections"] == 8 and r["route"] == "own"),
                   "eight_other_slower": all(r["counts"]["slower"] >= 3 for r in results if r["connections"] == 8 and r["route"] == "other"),
                   "one_no_faster": all(r["counts"]["faster"] == 0 for r in results if r["connections"] == 1)}
    return {"schema": "synapse-phase-gemm-summary/0.1", "status": "complete", "identity": identity,
            "stream_checksum": stream_checksum, "processes": processes, "cells": results,
            "route_contrasts": contrasts, "predictions": predictions,
            "limitations": ["Correctness and requested environment are reported by the process and receipt.",
                            "Requested connection counts do not measure queue mapping or overlap."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.directory), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
