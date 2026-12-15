#!/usr/bin/env python3
"""Minimal local entry point. No external dependencies and no research results."""
import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def estimate(parameters_b, bits, bandwidth_gbs, utilization):
    """Memory-only upper bound for dense batch-1 decode under full weight reads."""
    values = (parameters_b, bits, bandwidth_gbs, utilization)
    if not all((type(x) is int or (type(x) is float and math.isfinite(x))) and x > 0 for x in values) or utilization > 1:
        raise ValueError("positive finite inputs required; utilization must be <= 1")
    # Keep intermediate products in range until both reported values are known.
    weight = Fraction(parameters_b) * Fraction(bits) / 8
    effective_bandwidth = Fraction(bandwidth_gbs) * Fraction(utilization)
    try:
        weight_gb = float(weight)
        rate = float(effective_bandwidth / weight)
    except OverflowError as exc:
        raise ValueError("weight size and rate must be representable as positive finite numbers") from exc
    if not all(math.isfinite(value) and value > 0 for value in (weight_gb, rate)):
        raise ValueError("weight size and rate must be representable as positive finite numbers")
    return {
        "evidence_class": "derived",
        "model": "dense-batch1-full-packed-weight-read",
        "weight_gb_decimal": weight_gb,
        "memory_only_tokens_per_second_upper_bound": rate,
        "omits": ["KV cache", "quantization metadata", "compute", "communication", "host overhead"],
        "not_a_hardware_measurement": True,
    }


def smoke():
    r = estimate(32, 4, 256, 0.7)
    if not math.isclose(r["weight_gb_decimal"], 16) or not math.isclose(
        r["memory_only_tokens_per_second_upper_bound"], 11.2
    ):
        raise RuntimeError("arithmetic fixture failed")
    return {"status": "pass", "evidence_class": "synthetic", "checks": ["packed weights", "memory bound"], "hardware_benchmark": False}


def doctor():
    paths = {name: shutil.which(name) for name in ("git", "nvidia-smi", "nvcc", "llama-bench", "cmake")}
    report = {
        "evidence_class": "inventory",
        "python": platform.python_version(),
        "python_supported": sys.version_info >= (3, 10),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "executables_present": {k: bool(v) for k, v in paths.items()},
        "gpu_inventory": None,
        "gpu_inventory_error": None,
        "hardware_benchmark": False,
    }
    if paths["nvidia-smi"]:
        try:
            proc = subprocess.run(
                [paths["nvidia-smi"], "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0:
                report["gpu_inventory"] = proc.stdout.strip().splitlines()
            else:
                report["gpu_inventory_error"] = "nvidia-smi exited " + str(proc.returncode)
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["gpu_inventory_error"] = type(exc).__name__
    return report


def initialize():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ required")
    if not shutil.which("git"):
        raise SystemExit("Git required")
    # Delegate identity, clean-tree checks, branch creation and generation to ResearchGraph.
    code = subprocess.run([sys.executable, "init.py", "--fork"], cwd=ROOT, check=False).returncode
    if code == 0:
        print("Read docs/SYNAPSE-AGENT-START.md; review and commit setup before preregistration.")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "smoke", "init"):
        sub.add_parser(name)
    est = sub.add_parser("estimate", help="analytical memory-only upper bound; not a benchmark")
    est.add_argument("--parameters-b", type=float, required=True)
    est.add_argument("--bits", type=float, required=True)
    est.add_argument("--bandwidth-gbs", type=float, required=True)
    est.add_argument("--utilization", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.command == "init":
        return initialize()
    try:
        if args.command == "doctor":
            report = doctor()
        elif args.command == "smoke":
            report = smoke()
        else:
            report = estimate(args.parameters_b, args.bits, args.bandwidth_gbs, args.utilization)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
