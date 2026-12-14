#!/usr/bin/env python3
"""Run a preregistered llama-bench command matrix and retain raw outputs."""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = re.compile(r"^[0-9a-f]{64}$")
EXECUTABLE_SHA = MODEL_SHA
NATIVE_ID = re.compile(r"^[IQ]-[0-9]{4}$")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(manifest):
    """Reject planning fixtures and incomplete manifests before execution."""
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-experiment/0.1":
        raise ValueError("unsupported experiment manifest schema")
    if manifest.get("status") != "preregistered":
        raise ValueError("manifest status must be preregistered")
    if not NATIVE_ID.fullmatch(str(manifest.get("iteration_id", ""))):
        raise ValueError("manifest needs a native iteration_id")
    if not NATIVE_ID.fullmatch(str(manifest.get("question_id", ""))):
        raise ValueError("manifest needs a native question_id")

    workload = manifest.get("workload") or {}
    if not MODEL_SHA.fullmatch(str(workload.get("model_sha256", ""))):
        raise ValueError("workload.model_sha256 must be a SHA-256 digest")

    reference = manifest.get("reference") or {}
    if not str(reference.get("llama_cpp_revision", "")).strip():
        raise ValueError("reference.llama_cpp_revision must pin the llama.cpp source")
    if not EXECUTABLE_SHA.fullmatch(str(reference.get("llama_bench_sha256", ""))):
        raise ValueError("reference.llama_bench_sha256 must pin the executable")

    protocol = manifest.get("protocol") or {}
    for key in ("warmup", "repetitions"):
        value = protocol.get(key)
        if not isinstance(value, int) or value < (0 if key == "warmup" else 1):
            raise ValueError("protocol.%s must be a valid count" % key)
    for key in ("quality_gate", "measurement_boundary", "stop_criteria"):
        if not isinstance(protocol.get(key), str) or not protocol[key].strip():
            raise ValueError("protocol.%s must be specified" % key)

    budget = manifest.get("budget") or {}
    max_minutes = budget.get("max_minutes")
    if not isinstance(max_minutes, (int, float)) or max_minutes <= 0:
        raise ValueError("budget.max_minutes must be positive")

    commands = manifest.get("commands")
    if not isinstance(commands, list) or not commands:
        raise ValueError("manifest needs a frozen commands list")
    seen = set()
    backends = set()
    counts = {}
    for item in commands:
        if not isinstance(item, dict):
            raise ValueError("each command must be an object")
        command_id = item.get("id")
        if not isinstance(command_id, str) or not command_id or command_id in seen:
            raise ValueError("command ids must be non-empty and unique")
        seen.add(command_id)
        backend = item.get("backend")
        if backend not in ("cpu", "cuda"):
            raise ValueError("command backend must be cpu or cuda")
        backends.add(backend)
        cell = item.get("cell")
        phase = item.get("phase")
        if not isinstance(cell, str) or not cell.strip():
            raise ValueError("each command needs a workload cell id")
        if phase not in ("warmup", "measurement"):
            raise ValueError("command phase must be warmup or measurement")
        counts[(cell, backend, phase)] = counts.get((cell, backend, phase), 0) + 1
        argv = item.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("each command needs an argv string list")
        if argv.count("{model}") != 1:
            raise ValueError("each command argv must contain exactly one {model} placeholder")
        repeat_flags = [i for i, arg in enumerate(argv) if arg == "-r"]
        if len(repeat_flags) != 1 or repeat_flags[0] + 1 >= len(argv):
            raise ValueError("each command argv must set one llama-bench -r count")
        try:
            argv_repetitions = int(argv[repeat_flags[0] + 1])
        except ValueError as exc:
            raise ValueError("llama-bench -r must have an integer count") from exc
        expected_repetitions = 1 if phase == "warmup" else protocol["repetitions"]
        if argv_repetitions != expected_repetitions:
            raise ValueError("llama-bench -r must match the declared warmup or measurement count")
    if backends != {"cpu", "cuda"}:
        raise ValueError("commands must cover both cpu and cuda backends")
    for cell in {item["cell"] for item in commands}:
        for backend in ("cpu", "cuda"):
            if counts.get((cell, backend, "warmup"), 0) != protocol["warmup"]:
                raise ValueError("each cell/backend needs the declared warmup command count")
            if counts.get((cell, backend, "measurement"), 0) != 1:
                raise ValueError("each cell/backend needs one measurement command with the declared -r count")
    return manifest


def host_inventory(bench_path):
    result = {
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "llama_bench_executable_sha256": sha256_file(bench_path),
    }
    doctor = subprocess.run(
        [sys.executable, str(ROOT / "synapse.py"), "doctor"],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )
    result["synapse_doctor"] = {
        "returncode": doctor.returncode,
        "stdout": doctor.stdout,
        "stderr": doctor.stderr,
    }
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def as_bytes(value):
    if isinstance(value, bytes):
        return value
    return str(value or "").encode("utf-8", errors="replace")


def run(manifest_path, model_path, bench, output_root):
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest = validate_manifest(json.loads(manifest_bytes.decode("utf-8")))
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise ValueError("model file does not exist")
    model_sha = sha256_file(model_path)
    if model_sha != manifest["workload"]["model_sha256"]:
        raise ValueError("model SHA-256 does not match the preregistered manifest")

    bench_path = shutil.which(str(bench))
    if not bench_path and Path(bench).is_file():
        bench_path = str(Path(bench).resolve())
    if not bench_path:
        raise ValueError("llama-bench executable was not found")
    executable_sha = sha256_file(bench_path)
    if executable_sha != manifest["reference"]["llama_bench_sha256"]:
        raise ValueError("llama-bench SHA-256 does not match the preregistered manifest")

    allowed_root = (ROOT / "dist" / "synapse").resolve()
    output_root = Path(output_root)
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    else:
        output_root = output_root.resolve()
    if output_root != allowed_root and not allowed_root in output_root.parents:
        raise ValueError("raw run outputs must stay under dist/synapse/")

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + manifest_sha[:12]
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_bytes(manifest_bytes)
    write_json(run_dir / "host-inventory.json", host_inventory(bench_path))

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    deadline = time.monotonic() + float(manifest["budget"]["max_minutes"]) * 60
    results = []
    summary = {
        "schema": "synapse-benchmark-run/0.1",
        "run_id": run_id,
        "status": "running",
        "evidence_class": None,
        "iteration_id": manifest["iteration_id"],
        "question_id": manifest["question_id"],
        "manifest_sha256": manifest_sha,
        "model_sha256": model_sha,
        "model_path_local": str(model_path),
        "started_utc": started,
        "energy_joules": None,
        "energy_missing_reason": "This runner does not measure system energy.",
        "commands": results,
    }
    write_json(run_dir / "run.json", summary)

    for index, command in enumerate(manifest["commands"], start=1):
        if time.monotonic() >= deadline:
            results.append({"id": command["id"], "cell": command["cell"], "backend": command["backend"], "phase": command["phase"], "status": "not_started_budget_expired"})
            continue
        argv = [bench_path] + [arg.replace("{model}", str(model_path)) for arg in command["argv"]]
        remaining = max(0.01, deadline - time.monotonic())
        start = dt.datetime.now(dt.timezone.utc).isoformat()
        before = time.monotonic()
        try:
            proc = subprocess.run(
                argv, cwd=ROOT, capture_output=True, timeout=remaining, check=False,
            )
            stdout = proc.stdout
            stderr = proc.stderr
            returncode = proc.returncode
            status = "complete" if returncode == 0 else "failed"
        except subprocess.TimeoutExpired as exc:
            stdout = as_bytes(exc.stdout)
            stderr = as_bytes(exc.stderr)
            returncode = None
            status = "timed_out"
        except OSError as exc:
            stdout = b""
            stderr = ("%s: %s" % (type(exc).__name__, exc)).encode("utf-8", errors="replace")
            returncode = None
            status = "spawn_failed"

        stem = "%03d-%s" % (index, re.sub(r"[^A-Za-z0-9_.-]", "_", command["id"]))
        stdout_path = run_dir / (stem + ".stdout.txt")
        stderr_path = run_dir / (stem + ".stderr.txt")
        stdout_path.write_bytes(as_bytes(stdout))
        stderr_path.write_bytes(as_bytes(stderr))
        results.append({
            "id": command["id"],
            "cell": command["cell"],
            "backend": command["backend"],
            "phase": command["phase"],
            "llama_bench_repetitions": 1 if command["phase"] == "warmup" else manifest["protocol"]["repetitions"],
            "status": status,
            "argv": argv,
            "started_utc": start,
            "elapsed_seconds": time.monotonic() - before,
            "returncode": returncode,
            "stdout": {"path": stdout_path.name, "sha256": sha256_file(stdout_path)},
            "stderr": {"path": stderr_path.name, "sha256": sha256_file(stderr_path)},
        })
        summary["commands"] = results
        summary["status"] = "running"
        write_json(run_dir / "run.json", summary)
        if status in ("timed_out", "spawn_failed"):
            for pending in manifest["commands"][index:]:
                results.append({
                    "id": pending["id"],
                    "cell": pending["cell"],
                    "backend": pending["backend"],
                    "phase": pending["phase"],
                    "status": "not_started_after_previous_interruption",
                })
            break

    successful = any(item.get("status") == "complete" for item in results)
    all_complete = len(results) == len(manifest["commands"]) and all(item.get("status") == "complete" for item in results)
    summary["status"] = "complete" if all_complete else "partial"
    summary["evidence_class"] = "measured" if successful else None
    summary["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    summary["commands"] = results
    write_json(run_dir / "run.json", summary)
    return run_dir, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="committed preregistered JSON manifest")
    parser.add_argument("--model", required=True, help="local model file; its path stays in ignored run output")
    parser.add_argument("--bench", default="llama-bench", help="pinned llama-bench executable")
    parser.add_argument("--output-root", default="dist/synapse", help="must be dist/synapse/ or a child")
    args = parser.parse_args(argv)
    try:
        run_dir, summary = run(args.manifest, args.model, args.bench, args.output_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"run_dir": str(run_dir), "status": summary["status"], "evidence_class": summary["evidence_class"]}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
