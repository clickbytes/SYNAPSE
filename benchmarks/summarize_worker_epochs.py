"""Validate and summarize preregistered Q33 within-process worker epochs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.summarize_phase_primers import MODES, finite_positive
from benchmarks.verify_captured_run import _decode_json

PATHS = ("AAA", "ABA", "BAB", "BBB")
EXECUTABLE_SHA256 = "2e6a00251e59349abb42378a61a3cff6d01b6c53213ff25c9a7cafcec3a3f818"


def summarize(directory):
    directory = Path(directory)
    processes, identity = [], None
    checksums = {"compute": None, "memory": None}
    for block in range(4):
        ordered = PATHS if block < 2 else PATHS[2:] + PATHS[:2]
        if block % 2:
            ordered = tuple(reversed(ordered))
        names = [MODES[((j + (4 if block >= 2 else 0)) % 8) if block % 2 == 0
                       else 7 - ((j + (4 if block >= 2 else 0)) % 8)] for j in range(8)]
        for position, path in enumerate(ordered):
            stem = f"q33-{block}-{path}"
            raw = (directory / (stem + ".out")).read_bytes()
            receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
            stderr = (directory / (stem + ".err")).read_text(encoding="utf-8")
            expected_receipt = {"block": block, "position": position, "path": path, "returncode": 0,
                                "executable_sha256": EXECUTABLE_SHA256}
            if not isinstance(receipt, dict) or any(type(receipt.get(k)) is not type(v) or receipt.get(k) != v
                                                    for k, v in expected_receipt.items()):
                raise ValueError(f"{stem}: invalid receipt")
            expected_env = {"CUDA_MODULE_LOADING": "EAGER", "CUDA_DEVICE_MAX_CONNECTIONS": "8",
                            "CUDA_DEVICE_MAX_COPY_CONNECTIONS": None, "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": None}
            env = receipt.get("env")
            if not isinstance(env, dict) or any(k not in env or env[k] != v for k, v in expected_env.items()):
                raise ValueError(f"{stem}: invalid requested environment")
            if re.findall(r"(?m)^module_loading=(LAZY|EAGER)\s*$", stderr) != ["EAGER"]:
                raise ValueError(f"{stem}: invalid effective module loading")
            lines = raw.splitlines()
            if len(lines) != 169 or any(not x.strip() for x in lines):
                raise ValueError(f"{stem}: incomplete JSONL")
            measured = {}
            for i, line in enumerate(lines):
                row = _decode_json(line, stem)
                if not isinstance(row, dict):
                    raise ValueError(f"{stem}: invalid record")
                j = i - 1
                mode = "compute" if i == 0 else names[j % 8]
                iteration = 0 if i == 0 else j // 8 + 1
                expected = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": block,
                            "iteration": iteration, "order_index": 0 if i == 0 else j % 8 + 1,
                            "warmup": True if i == 0 else ((iteration - 1) % 7 < 2),
                            "trace_only": False, "correct": True, "device_ordinal": 0,
                            "compute_blocks": 24, "compute_threads": 128, "rounds": 200000,
                            "memory_blocks": 96, "memory_threads": 256, "memory_words": 16777216}
                if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"{stem}: invalid metadata or correctness at row {i + 1}")
                current = tuple(row.get(k) for k in ("pci", "sm", "runtime_version", "driver_version"))
                if (not all(isinstance(v, str) and v for v in current[:2]) or
                        any(type(v) is not int or v <= 0 for v in current[2:])):
                    raise ValueError(f"{stem}: invalid device identity")
                if identity is not None and current != identity:
                    raise ValueError(f"{stem}: identity differs")
                identity = current
                envelope = row.get("device_envelope_ms")
                if not finite_positive(envelope) or type(row.get("host_ns")) is not int or row["host_ns"] <= 0:
                    raise ValueError(f"{stem}: invalid timing")
                for role in ("compute", "memory"):
                    active = mode != ("memory" if role == "compute" else "compute")
                    duration, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
                    if active:
                        if (not finite_positive(duration) or duration > envelope + .001 or not isinstance(checksum, str)
                                or not checksum.isascii() or not checksum.isdigit()):
                            raise ValueError(f"{stem}: invalid {role} output")
                        if checksums[role] is not None and checksums[role] != checksum:
                            raise ValueError(f"{stem}: {role} checksum differs")
                        checksums[role] = checksum
                    elif duration is not None or checksum is not None:
                        raise ValueError(f"{stem}: unexpected {role} output")
                if i and not row["warmup"]:
                    measured[(iteration, mode)] = envelope
            epochs = []
            for epoch, role in enumerate(path):
                ratios = {d: median(measured[(r, "common_" + d)] / measured[(r, "serial_" + d)]
                                    for r in range(epoch * 7 + 3, epoch * 7 + 8)) for d in ("cm", "mc")}
                if any(not finite_positive(v) for v in ratios.values()):
                    raise ValueError(f"{stem}: invalid ratio")
                classification = "fast" if all(v < .95 for v in ratios.values()) else (
                    "slow" if all(v > 1.05 for v in ratios.values()) else "mixed")
                epochs.append({"epoch": epoch + 1, "role": role, "ratios": ratios, "classification": classification})
            actual = [e["classification"] for e in epochs]
            predicted = ["fast" if role == "A" else "slow" for role in path]
            processes.append({"block": block, "position": position, "path": path, "epochs": epochs,
                              "classification": actual, "matches_predicted_path": actual == predicted,
                              "stdout_sha256": hashlib.sha256(raw).hexdigest()})
    outcomes = {path: {"matches": sum(p["matches_predicted_path"] for p in processes if p["path"] == path),
                       "passes": sum(p["matches_predicted_path"] for p in processes if p["path"] == path) >= 3}
                for path in PATHS}
    return {"schema": "synapse-worker-epochs-summary/0.1", "status": "complete", "identity": identity,
            "checksums": checksums, "processes": processes, "paths": outcomes,
            "prediction_success": all(v["passes"] for v in outcomes.values()),
            "limitations": ["Configuration and correctness are reported by process and receipt.",
                            "Logical worker roles do not establish physical queue mapping or overlap."]}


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
