"""Fit three preregistered penalty models on Q28 and score Q30 held-out shapes."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.summarize_phase_primers import MODES, finite_positive
from benchmarks.verify_captured_run import _decode_json

MODELS = ("compute", "memory", "pooled")
DIRECTIONS = ("cm", "mc")


def load_process(directory, stem, rounds, mib, identity, checksums):
    raw = (directory / (stem + ".out")).read_bytes()
    receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
    err = (directory / (stem + ".err")).read_text(encoding="utf-8")
    if (not isinstance(receipt, dict) or type(receipt.get("returncode")) is not int or receipt["returncode"] != 0
            or receipt.get("requested_connections") != "8" or receipt.get("requested_loading") != "EAGER"
            or "copy_connections_override" not in receipt or receipt["copy_connections_override"] is not None):
        raise ValueError(f"{stem}: invalid process receipt")
    if re.findall(r"(?m)^module_loading=(LAZY|EAGER)\s*$", err) != ["EAGER"]:
        raise ValueError(f"{stem}: effective loading mismatch")
    argv = receipt.get("argv")
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise ValueError(f"{stem}: invalid argv")
    for key, value in (("--block", "3"), ("--prime", "compute"),
                       ("--compute-rounds", str(rounds)), ("--memory-mib", str(mib))):
        if argv.count(key) != 1 or argv[argv.index(key) + 1:argv.index(key) + 2] != [value]:
            raise ValueError(f"{stem}: invalid {key}")
    if argv.count("--swap-prime-stream") != 1:
        raise ValueError(f"{stem}: invalid primer stream")
    lines = raw.splitlines()
    if len(lines) != 57 or any(not line.strip() for line in lines):
        raise ValueError(f"{stem}: incomplete JSONL")
    names = [MODES[7 - ((j + 4) % 8)] for j in range(8)]
    measured = {}
    for i, line in enumerate(lines):
        row = _decode_json(line, stem)
        if not isinstance(row, dict):
            raise ValueError(f"{stem}: invalid row")
        j = i - 1
        mode = "compute" if i == 0 else names[j % 8]
        expected = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": 3,
                    "order_index": 0 if i == 0 else j % 8 + 1, "iteration": 0 if i == 0 else j // 8 + 1,
                    "warmup": True if i == 0 else j // 8 < 2, "trace_only": False, "correct": True,
                    "device_ordinal": 0, "compute_blocks": 24, "compute_threads": 128, "rounds": rounds,
                    "memory_blocks": 96, "memory_threads": 256, "memory_words": mib * 1024 * 1024 // 4}
        if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{stem}: invalid metadata or correctness at row {i + 1}")
        current = tuple(row.get(k) for k in ("pci", "sm", "runtime_version", "driver_version"))
        if (not all(isinstance(v, str) and v for v in current[:2]) or
                any(type(v) is not int or v <= 0 for v in current[2:])):
            raise ValueError(f"{stem}: invalid device identity")
        if identity is not None and current != identity:
            raise ValueError(f"{stem}: device identity differs")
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
                shape = rounds if role == "compute" else mib
                if shape in checksums[role] and checksums[role][shape] != checksum:
                    raise ValueError(f"{stem}: inconsistent {role} checksum")
                checksums[role][shape] = checksum
            elif duration is not None or checksum is not None:
                raise ValueError(f"{stem}: unexpected {role} output")
        if i and not row["warmup"]:
            measured[(row["iteration"], mode)] = envelope
    pairs = {d: [(measured[(n, "compute")], measured[(n, "memory")], measured[(n, "common_" + d)])
                 for n in range(3, 8)] for d in DIRECTIONS}
    return {"stem": stem, "rounds": rounds, "mib": mib,
            "stdout_sha256": hashlib.sha256(raw).hexdigest(), "pairs": pairs}, identity


def coefficient(model, c, m, actual):
    if model == "compute":
        return (actual - m) / c
    if model == "memory":
        return (actual - c) / m
    return actual / (c + m)


def predict(model, a, c, m):
    return m + a * c if model == "compute" else c + a * m if model == "memory" else a * (c + m)


def summarize(train_directory, holdout_directory):
    train, holdout, identity = [], [], None
    checksums = {"compute": {}, "memory": {}}
    for rounds in (50000, 200000, 400000):
        for mib in (16, 32, 64):
            for sweep in range(3):
                p, identity = load_process(Path(train_directory), f"q28-{sweep}-{rounds}-{mib}-other-8",
                                           rounds, mib, identity, checksums)
                train.append(p)
    for rounds in (75000, 125000, 300000):
        for mib in (24, 48):
            for sweep in range(4):
                p, identity = load_process(Path(holdout_directory), f"q30-{sweep}-{rounds}-{mib}",
                                           rounds, mib, identity, checksums)
                holdout.append(p)
    coefficients = {model: {d: median(median(coefficient(model, *sample) for sample in p["pairs"][d])
                                      for p in train) for d in DIRECTIONS} for model in MODELS}
    if any(not finite_positive(coefficients[m][d]) for m in MODELS for d in DIRECTIONS):
        raise ValueError("fitted coefficient must be finite and positive")
    for p in holdout:
        p["errors"] = {model: {d: median(abs(predict(model, coefficients[model][d], c, m) - actual) / actual
                                         for c, m, actual in p["pairs"][d]) for d in DIRECTIONS}
                       for model in MODELS}
        del p["pairs"]
    shapes = []
    for rounds in (75000, 125000, 300000):
        for mib in (24, 48):
            group = [p for p in holdout if (p["rounds"], p["mib"]) == (rounds, mib)]
            errors = {model: {d: median(p["errors"][model][d] for p in group) for d in DIRECTIONS} for model in MODELS}
            shapes.append({"rounds": rounds, "mib": mib, "errors": errors,
                           "passes": {model: all(errors[model][d] <= .1 for d in DIRECTIONS) for model in MODELS}})
    passes = {model: sum(shape["passes"][model] for shape in shapes) >= 5 for model in MODELS}
    return {"schema": "synapse-phase-penalty-summary/0.1", "status": "complete", "identity": identity,
            "checksums_by_shape": checksums, "coefficients": coefficients,
            "training": [{k: v for k, v in p.items() if k != "pairs"} for p in train],
            "heldout_processes": holdout, "heldout_shapes": shapes, "passes": passes,
            "limitations": ["Predictions use measured held-out solo envelopes from the same process and round.",
                            "Process configuration and output correctness are self-reported."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_directory", type=Path)
    parser.add_argument("holdout_directory", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.train_directory, args.holdout_directory), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
