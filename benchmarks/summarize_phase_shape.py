"""Validate and summarize the frozen Q28 held-out workload-shape grid."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.summarize_phase_primers import MODES, finite_positive
from benchmarks.verify_captured_run import _decode_json

ROUNDS = (50000, 200000, 400000)
MIB = (16, 32, 64)
CONFIGS = ("matched-8", "other-8", "matched-1")
DIRECTIONS = ("cm", "mc")


def summarize(directory):
    directory = Path(directory)
    processes, identity = [], None
    sums = {"compute": {}, "memory": {}}
    names = [MODES[7 - ((j + 4) % 8)] for j in range(8)]
    for rounds in ROUNDS:
        for mib in MIB:
            for config in CONFIGS:
                for sweep in range(3):
                    stem = f"q28-{sweep}-{rounds}-{mib}-{config}"
                    raw = (directory / (stem + ".out")).read_bytes()
                    receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
                    stderr = (directory / (stem + ".err")).read_text(encoding="utf-8")
                    if (not isinstance(receipt, dict) or type(receipt.get("returncode")) is not int
                            or receipt["returncode"] != 0):
                        raise ValueError(f"{stem}: missing successful receipt")
                    if (receipt.get("requested_connections") != ("1" if config == "matched-1" else "8")
                            or receipt.get("requested_loading") != "EAGER"
                            or "copy_connections_override" not in receipt or receipt["copy_connections_override"] is not None):
                        raise ValueError(f"{stem}: requested environment mismatch")
                    if re.findall(r"(?m)^module_loading=(LAZY|EAGER)\s*$", stderr) != ["EAGER"]:
                        raise ValueError(f"{stem}: effective module policy mismatch")
                    argv = receipt.get("argv")
                    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
                        raise ValueError(f"{stem}: invalid argv")
                    for key, value in (("--block", "3"), ("--prime", "compute"),
                                       ("--compute-rounds", str(rounds)), ("--memory-mib", str(mib))):
                        if argv.count(key) != 1 or argv[argv.index(key) + 1:argv.index(key) + 2] != [value]:
                            raise ValueError(f"{stem}: invalid {key}")
                    if argv.count("--swap-prime-stream") != int(config == "other-8"):
                        raise ValueError(f"{stem}: primer stream mismatch")
                    lines = raw.splitlines()
                    if len(lines) != 57 or any(not line.strip() for line in lines):
                        raise ValueError(f"{stem}: missing records")
                    measured = {}
                    for i, line in enumerate(lines):
                        row = _decode_json(line, stem)
                        if not isinstance(row, dict):
                            raise ValueError(f"{stem}: invalid record")
                        j = i - 1
                        mode = "compute" if i == 0 else names[j % 8]
                        expected = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": 3,
                                    "order_index": 0 if i == 0 else j % 8 + 1,
                                    "iteration": 0 if i == 0 else j // 8 + 1,
                                    "warmup": True if i == 0 else j // 8 < 2,
                                    "trace_only": False, "correct": True, "device_ordinal": 0,
                                    "compute_blocks": 24, "compute_threads": 128, "rounds": rounds,
                                    "memory_blocks": 96, "memory_threads": 256, "memory_words": mib * 1024 * 1024 // 4}
                        if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in expected.items()):
                            raise ValueError(f"{stem}: invalid row {i + 1}")
                        ident = tuple(row.get(k) for k in ("pci", "sm", "runtime_version", "driver_version"))
                        if (not all(isinstance(v, str) and v for v in ident[:2]) or
                                any(type(v) is not int or v <= 0 for v in ident[2:])):
                            raise ValueError(f"{stem}: invalid device identity")
                        if identity is not None and ident != identity:
                            raise ValueError(f"{stem}: device identity differs")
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
                                shape = rounds if role == "compute" else mib
                                if shape in sums[role] and sums[role][shape] != checksum:
                                    raise ValueError(f"{stem}: inconsistent {role} checksum")
                                sums[role][shape] = checksum
                            elif duration is not None or checksum is not None:
                                raise ValueError(f"{stem}: unexpected {role} result")
                        if i and not row["warmup"]:
                            measured[(row["iteration"], mode)] = envelope
                    pairs = {}
                    for direction in DIRECTIONS:
                        pairs[direction] = []
                        for n in range(3, 8):
                            c, m = measured[(n, "compute")], measured[(n, "memory")]
                            bound = max(c, m) if config == "matched-8" else c + m
                            obs = measured[(n, "common_" + direction)]
                            if not finite_positive(bound) or not finite_positive(obs / bound):
                                raise ValueError(f"{stem}: invalid prediction input")
                            pairs[direction].append((bound, obs))
                    processes.append({"sweep": sweep, "rounds": rounds, "mib": mib, "config": config,
                                      "stdout_sha256": hashlib.sha256(raw).hexdigest(), "pairs": pairs})
    multipliers = {}
    for config in CONFIGS:
        multipliers[config] = {}
        for direction in DIRECTIONS:
            cohort = [p for p in processes if p["config"] == config and p["rounds"] == 200000 and p["mib"] == 64]
            multipliers[config][direction] = median(median(obs / bound for bound, obs in p["pairs"][direction]) for p in cohort)
    for p in processes:
        p["errors"] = {}
        for direction in DIRECTIONS:
            p["errors"][direction] = {label: median(abs(scale * bound - obs) / obs for bound, obs in p["pairs"][direction])
                                      for label, scale in (("scaled", multipliers[p["config"]][direction]), ("unscaled", 1.0))}
        del p["pairs"]
    shapes = []
    for config in CONFIGS:
        for rounds in ROUNDS:
            for mib in MIB:
                if (rounds, mib) == (200000, 64):
                    continue
                group = [p for p in processes if (p["config"], p["rounds"], p["mib"]) == (config, rounds, mib)]
                errors = {d: {label: median(p["errors"][d][label] for p in group) for label in ("scaled", "unscaled")}
                          for d in DIRECTIONS}
                shapes.append({"config": config, "rounds": rounds, "mib": mib, "errors": errors,
                               "scaled_pass": all(errors[d]["scaled"] <= .10 for d in DIRECTIONS),
                               "unscaled_pass": all(errors[d]["unscaled"] <= .10 for d in DIRECTIONS)})
    outcomes = {config: {label: sum(s[label + "_pass"] for s in shapes if s["config"] == config) >= 7
                         for label in ("scaled", "unscaled")} for config in CONFIGS}
    return {"schema": "synapse-phase-shape-summary/0.1", "status": "complete", "identity": identity,
            "checksums_by_shape": sums, "multipliers": multipliers, "processes": processes,
            "heldout_shapes": shapes, "configuration_pass": outcomes,
            "limitations": ["Predictions condition on measured solo envelopes from each held-out process and round.",
                            "Collector correctness and process receipts are self-reported; configuration is declared.",
                            "These results do not establish physical queue mapping or overlap."]}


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
