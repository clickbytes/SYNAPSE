"""Validate and grade Q37 stream-priority readiness captures."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from benchmarks.summarize_phase_primers import MODES, finite_positive
from benchmarks.verify_captured_run import _decode_json

PRIORITIES = ("equal", "compute-high", "memory-high")
ROUTES = ("own", "other")
SHA = "13428306d622f648587cabdf439cf33ddc81bb78cd95b0b5ba3fb1d25beef16e"


def summarize(directory):
    directory = Path(directory)
    cells = [(r, p) for r in ROUTES for p in PRIORITIES]
    processes, identity = [], None
    checksums = {"compute": None, "memory": None}
    priority_range = None
    for block in range(4):
        ordered = cells if block < 2 else cells[3:] + cells[:3]
        if block % 2:
            ordered = list(reversed(ordered))
        names = [MODES[((j + (4 if block >= 2 else 0)) % 8) if block % 2 == 0
                       else 7 - ((j + (4 if block >= 2 else 0)) % 8)] for j in range(8)]
        for position, (route, priority) in enumerate(ordered):
            stem = f"q37-{block}-{route}-{priority}"
            raw = (directory / (stem + ".out")).read_bytes()
            receipt = _decode_json((directory / (stem + ".json")).read_bytes(), stem)
            stderr = (directory / (stem + ".err")).read_text(encoding="utf-8")
            expected = {"block": block, "position": position, "route": route, "priority": priority,
                        "returncode": 0, "executable_sha256": SHA}
            if not isinstance(receipt, dict) or any(type(receipt.get(k)) is not type(v) or receipt.get(k) != v
                                                    for k, v in expected.items()):
                raise ValueError(f"{stem}: invalid receipt")
            env = receipt.get("env")
            expected_env = {"CUDA_MODULE_LOADING": "EAGER", "CUDA_DEVICE_MAX_CONNECTIONS": "8",
                            "CUDA_DEVICE_MAX_COPY_CONNECTIONS": None, "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": None}
            if not isinstance(env, dict) or any(k not in env or env[k] != v for k, v in expected_env.items()):
                raise ValueError(f"{stem}: invalid requested environment")
            argv = receipt.get("argv")
            tail = ["--prime", "compute", "--worker-priority", priority, "--block", str(block)]
            if route == "other":
                tail.append("--swap-prime-stream")
            if not isinstance(argv, list) or len(argv) != len(tail) + 1 or not isinstance(argv[0], str) or argv[1:] != tail:
                raise ValueError(f"{stem}: invalid argv")
            if re.findall(r"(?m)^module_loading=(LAZY|EAGER)\s*$", stderr) != ["EAGER"]:
                raise ValueError(f"{stem}: invalid effective module loading")
            matches = re.findall(r"(?m)^worker_priority=(equal|compute-high|memory-high) least=(-?\d+) greatest=(-?\d+) compute=(-?\d+) memory=(-?\d+)\s*$", stderr)
            if len(matches) != 1 or matches[0][0] != priority:
                raise ValueError(f"{stem}: invalid priority status")
            least, greatest, cp, mp = map(int, matches[0][1:])
            expected_priority = (0, 0) if priority == "equal" else ((greatest, least) if priority == "compute-high" else (least, greatest))
            if greatest >= least or (cp, mp) != expected_priority:
                raise ValueError(f"{stem}: priority range/readback mismatch")
            if priority_range is not None and priority_range != (least, greatest):
                raise ValueError(f"{stem}: priority range differs")
            priority_range = (least, greatest)
            lines = raw.splitlines()
            if len(lines) != 57 or any(not line.strip() for line in lines):
                raise ValueError(f"{stem}: incomplete JSONL")
            measured = {}
            for i, line in enumerate(lines):
                row = _decode_json(line, stem)
                if not isinstance(row, dict):
                    raise ValueError(f"{stem}: invalid record")
                j = i - 1
                mode = "compute" if i == 0 else names[j % 8]
                iteration = 0 if i == 0 else j // 8 + 1
                required = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": block,
                            "iteration": iteration, "order_index": 0 if i == 0 else j % 8 + 1,
                            "warmup": True if i == 0 else iteration <= 2, "trace_only": False,
                            "correct": True, "device_ordinal": 0, "compute_blocks": 24, "compute_threads": 128,
                            "rounds": 200000, "memory_blocks": 96, "memory_threads": 256, "memory_words": 16777216}
                if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in required.items()):
                    raise ValueError(f"{stem}: invalid record {i + 1}")
                current = tuple(row.get(k) for k in ("pci", "sm", "runtime_version", "driver_version"))
                if (not all(isinstance(v, str) and v for v in current[:2]) or
                        any(type(v) is not int or v <= 0 for v in current[2:])):
                    raise ValueError(f"{stem}: invalid identity")
                if identity is not None and current != identity:
                    raise ValueError(f"{stem}: identity differs")
                identity = current
                envelope = row.get("device_envelope_ms")
                if not finite_positive(envelope) or type(row.get("host_ns")) is not int or row["host_ns"] <= 0:
                    raise ValueError(f"{stem}: invalid envelope")
                for role in ("compute", "memory"):
                    active = mode != ("memory" if role == "compute" else "compute")
                    duration, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
                    if active:
                        if (not finite_positive(duration) or duration > envelope + .001 or not isinstance(checksum, str)
                                or not checksum.isascii() or not checksum.isdigit()):
                            raise ValueError(f"{stem}: invalid {role} output")
                        if checksums[role] is not None and checksums[role] != checksum:
                            raise ValueError(f"{stem}: {role} checksum mismatch")
                        checksums[role] = checksum
                    elif duration is not None or checksum is not None:
                        raise ValueError(f"{stem}: unexpected {role} output")
                if i and not row["warmup"]:
                    measured[(iteration, mode)] = row
            orders = {}
            for direction in ("cm", "mc"):
                common = [measured[(n, "common_" + direction)] for n in range(3, 8)]
                ratios = [row["device_envelope_ms"] / measured[(n, "serial_" + direction)]["device_envelope_ms"]
                          for n, row in zip(range(3, 8), common)]
                if any(not finite_positive(v) for v in ratios):
                    raise ValueError(f"{stem}: invalid ratio")
                ratio = median(ratios)
                orders[direction] = {"ratio": ratio, "class": "faster" if ratio < .95 else "slower" if ratio > 1.05 else "mixed",
                                     "compute_ms": median(row["compute_completion_ms"] for row in common),
                                     "memory_ms": median(row["memory_completion_ms"] for row in common),
                                     "pair_ms": median(row["device_envelope_ms"] for row in common)}
            processes.append({"block": block, "position": position, "route": route, "priority": priority,
                              "orders": orders, "stdout_sha256": hashlib.sha256(raw).hexdigest()})
    comparisons = []
    for route in ROUTES:
        for priority in ("compute-high", "memory-high"):
            for direction in ("cm", "mc"):
                vectors = {key: [] for key in ("compute_ms", "memory_ms", "pair_ms")}
                for block in range(4):
                    base = next(p for p in processes if (p["route"], p["priority"], p["block"]) == (route, "equal", block))
                    actual = next(p for p in processes if (p["route"], p["priority"], p["block"]) == (route, priority, block))
                    for key in vectors:
                        vectors[key].append((actual["orders"][direction][key] - base["orders"][direction][key]) * 1000)
                successes = sum(c <= -10 and p <= 5 for c, p in zip(vectors["compute_ms"], vectors["pair_ms"]))
                comparisons.append({"route": route, "priority": priority, "order": direction,
                                    "delta_us_vs_equal": vectors, "readiness_blocks": successes})
    primary = all(next(c for c in comparisons if (c["route"], c["priority"], c["order"]) ==
                       ("other", "compute-high", d))["readiness_blocks"] >= 3 for d in ("cm", "mc"))
    return {"schema": "synapse-worker-priority-summary/0.1", "status": "complete", "identity": identity,
            "priority_range": {"least": priority_range[0], "greatest": priority_range[1]}, "checksums": checksums,
            "processes": processes, "comparisons": comparisons, "primary_prediction": primary,
            "limitations": ["Readiness values are event completion offsets, not proof of preemption or resource use.",
                            "Correctness and requested configuration are process and receipt reports."]}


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
