#!/usr/bin/env python3
"""Run a preregistered llama-bench command matrix and retain raw outputs."""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .verify_build_files import verify_build_files
else:
    from verify_build_files import verify_build_files


ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = re.compile(r"^[0-9a-f]{64}$")
EXECUTABLE_SHA = MODEL_SHA
ITERATION_ID = re.compile(r"^I-[0-9]{4}$")
QUESTION_ID = re.compile(r"^Q-[0-9]{4}$")
SOURCE_REVISION = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(manifest):
    """Reject planning fixtures and incomplete manifests before execution."""
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-experiment/0.2":
        raise ValueError("unsupported experiment manifest schema")
    if manifest.get("status") != "preregistered":
        raise ValueError("manifest status must be preregistered")
    if not ITERATION_ID.fullmatch(str(manifest.get("iteration_id", ""))):
        raise ValueError("manifest needs a native iteration_id")
    if not QUESTION_ID.fullmatch(str(manifest.get("question_id", ""))):
        raise ValueError("manifest needs a native question_id")
    for section in ("workload", "reference", "protocol", "budget"):
        if not isinstance(manifest.get(section), dict):
            raise ValueError("manifest.%s must be an object" % section)

    workload = manifest.get("workload") or {}
    if not MODEL_SHA.fullmatch(str(workload.get("model_sha256", ""))):
        raise ValueError("workload.model_sha256 must be a SHA-256 digest")

    reference = manifest.get("reference") or {}
    if not SOURCE_REVISION.fullmatch(str(reference.get("llama_cpp_revision", ""))):
        raise ValueError("reference.llama_cpp_revision must be a full lowercase 40-character Git commit hash")
    if not EXECUTABLE_SHA.fullmatch(str(reference.get("llama_bench_sha256", ""))):
        raise ValueError("reference.llama_bench_sha256 must pin the executable")
    if "packaged_build_files" in reference:
        files = reference["packaged_build_files"]
        if not isinstance(files, list) or not files:
            raise ValueError("reference.packaged_build_files must be a non-empty list")

    protocol = manifest.get("protocol") or {}
    for key in ("warmup", "repetitions"):
        value = protocol.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < (0 if key == "warmup" else 1):
            raise ValueError("protocol.%s must be a valid count" % key)
    for key in ("quality_gate", "measurement_boundary", "stop_criteria"):
        if not isinstance(protocol.get(key), str) or not protocol[key].strip():
            raise ValueError("protocol.%s must be specified" % key)

    budget = manifest.get("budget") or {}
    max_minutes = budget.get("max_minutes")
    try:
        finite_minutes = isinstance(max_minutes, (int, float)) and math.isfinite(max_minutes)
    except OverflowError:
        finite_minutes = False
    if (
        isinstance(max_minutes, bool)
        or not isinstance(max_minutes, (int, float))
        or not finite_minutes
        or max_minutes <= 0
    ):
        raise ValueError("budget.max_minutes must be positive")
    max_output_bytes = budget.get("max_output_bytes")
    if not isinstance(max_output_bytes, int) or isinstance(max_output_bytes, bool) or max_output_bytes <= 0:
        raise ValueError("budget.max_output_bytes must be a positive integer")

    commands = manifest.get("commands")
    if not isinstance(commands, list) or not commands:
        raise ValueError("manifest needs a frozen commands list")
    seen = set()
    backends = set()
    counts = {}
    commands_by_key = {}
    measured = set()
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
        if phase == "warmup" and (cell, backend) in measured:
            raise ValueError("external warmup commands must precede their measurement")
        if phase == "measurement":
            measured.add((cell, backend))
        counts[(cell, backend, phase)] = counts.get((cell, backend, phase), 0) + 1
        argv = item.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("each command needs an argv string list")
        if argv.count("{model}") != 1:
            raise ValueError("each command argv must contain exactly one {model} placeholder")
        for flag in ("-m", "-ngl", "-t", "-o", "-d", "-b", "-ub", "-ctk", "-ctv"):
            _one_flag_value(argv, flag, command_id)
        if _one_flag_value(argv, "-m", command_id) != "{model}":
            raise ValueError("command %s must pass {model} as the -m model value" % command_id)
        if _one_flag_value(argv, "-o", command_id) != "json":
            raise ValueError("each command must request llama-bench JSON output with -o json")
        no_warmup_flag = "--no-warmup" in argv
        if protocol["warmup"] == 0 and no_warmup_flag:
            raise ValueError("protocol.warmup=0 uses llama-bench built-in warm-up; do not pass --no-warmup")
        if protocol["warmup"] > 0 and not no_warmup_flag:
            raise ValueError("external warm-up commands require --no-warmup on every command")
        scalar_options = ("-ngl", "-t", "-d", "-b", "-ub", "-ctk", "-ctv")
        option_values = {flag: _one_flag_value(argv, flag, command_id) for flag in scalar_options}
        if any("," in value for value in option_values.values()):
            raise ValueError("command %s must define one scalar value per cell; split comma sweeps into cells" % command_id)
        thread_count = _integer_value(option_values["-t"], "-t", command_id)
        if thread_count < 1:
            raise ValueError("command %s -t must be positive" % command_id)
        offload = _integer_value(option_values["-ngl"], "-ngl", command_id)
        if backend == "cpu" and offload != 0:
            raise ValueError("cpu command %s must request -ngl 0" % command_id)
        if backend == "cuda" and (offload == 0 or offload < -1):
            raise ValueError("cuda command %s must request GPU layers with -ngl > 0 or -1" % command_id)
        depth = _integer_value(option_values["-d"], "-d", command_id)
        batch = _integer_value(option_values["-b"], "-b", command_id)
        microbatch = _integer_value(option_values["-ub"], "-ub", command_id)
        if depth < 0 or batch < 1 or microbatch < 1 or microbatch > batch:
            raise ValueError("command %s needs non-negative -d and 1 <= -ub <= -b" % command_id)

        has_prompt = "-p" in argv
        has_generation = "-n" in argv
        has_combined = "-pg" in argv
        if has_combined == (has_prompt or has_generation) or (not has_combined and not (has_prompt and has_generation)):
            raise ValueError("each command must set either both -p and -n, or one -pg workload")
        if has_combined:
            prompt_and_generation = _one_flag_value(argv, "-pg", command_id).split(",")
            if len(prompt_and_generation) != 2:
                raise ValueError("command %s -pg must be one prompt,generation pair" % command_id)
            prompt, generation = [
                _integer_value(value, "-pg", command_id) for value in prompt_and_generation
            ]
        else:
            prompt = _integer_value(_one_flag_value(argv, "-p", command_id), "-p", command_id)
            generation = _integer_value(_one_flag_value(argv, "-n", command_id), "-n", command_id)
        if prompt < 0 or generation < 0 or prompt + generation < 1:
            raise ValueError("command %s needs non-negative prompt and generation counts with a non-empty workload" % command_id)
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
        commands_by_key.setdefault((cell, backend, phase), []).append(item)
    if backends != {"cpu", "cuda"}:
        raise ValueError("commands must cover both cpu and cuda backends")
    for cell in {item["cell"] for item in commands}:
        for backend in ("cpu", "cuda"):
            if counts.get((cell, backend, "warmup"), 0) != protocol["warmup"]:
                raise ValueError("each cell/backend needs the declared warmup command count")
            if counts.get((cell, backend, "measurement"), 0) != 1:
                raise ValueError("each cell/backend needs one measurement command with the declared -r count")

        for backend in ("cpu", "cuda"):
            measurement = commands_by_key[(cell, backend, "measurement")][0]
            expected_backend_argv = _without_flags(measurement["argv"], {"-r"})
            for warmup in commands_by_key.get((cell, backend, "warmup"), []):
                if _without_flags(warmup["argv"], {"-r"}) != expected_backend_argv:
                    raise ValueError("warm-up and measurement argv must match except for -r")

        for phase in ("warmup", "measurement"):
            cpu_rows = commands_by_key.get((cell, "cpu", phase), [])
            cuda_rows = commands_by_key.get((cell, "cuda", phase), [])
            cpu_signatures = {
                tuple(_without_flags(row["argv"], {"-ngl", "-r"})) for row in cpu_rows
            }
            cuda_signatures = {
                tuple(_without_flags(row["argv"], {"-ngl", "-r"})) for row in cuda_rows
            }
            if cpu_signatures != cuda_signatures:
                raise ValueError("CPU and CUDA commands for each cell must match except for -ngl and -r")
    return manifest


def _one_flag_value(argv, flag, command_id):
    positions = [index for index, value in enumerate(argv) if value == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise ValueError("command %s must set %s exactly once with a value" % (command_id, flag))
    return argv[positions[0] + 1]


def _integer_value(value, flag, command_id):
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError("command %s %s value must be an integer" % (command_id, flag)) from exc


def _without_flags(argv, ignored):
    result = []
    index = 0
    while index < len(argv):
        if argv[index] in ignored:
            index += 2
        else:
            result.append(argv[index])
            index += 1
    return result


def host_inventory(bench_path):
    inventory_path = ROOT / "experiments" / "inventory" / "host-2026-12-14.json"
    inventory_snapshot = None
    inventory_reference = None
    if inventory_path.is_file():
        inventory_bytes = inventory_path.read_bytes()
        inventory_reference = {
            "path": str(inventory_path.relative_to(ROOT)),
            "sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        }
        inventory_snapshot = json.loads(inventory_bytes.decode("utf-8"))

    project_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )
    project_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )
    result = {
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "llama_bench_executable_sha256": sha256_file(bench_path),
        "project_git_commit": project_revision.stdout.strip() if project_revision.returncode == 0 else None,
        "project_worktree_status": project_status.stdout,
        "project_worktree_clean": project_status.returncode == 0 and not project_status.stdout.strip(),
        "recorded_host_inventory": inventory_reference,
        "recorded_host_inventory_snapshot": inventory_snapshot,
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
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # Keep the original write or replace error.
        raise


def verify_manifest_committed(manifest_path, manifest_bytes):
    manifest_path = Path(manifest_path).resolve()
    try:
        relative_path = manifest_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("preregistered manifest must be inside the project repository") from exc
    try:
        committed = subprocess.run(
            ["git", "show", "HEAD:" + relative_path],
            cwd=ROOT, capture_output=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("could not verify the preregistered manifest at Git HEAD") from exc
    if committed.returncode != 0 or committed.stdout != manifest_bytes:
        raise ValueError("preregistered manifest must exactly match a file committed at Git HEAD")


def as_bytes(value):
    if isinstance(value, bytes):
        return value
    return str(value or "").encode("utf-8", errors="replace")


def run(manifest_path, model_path, bench, output_root):
    manifest_path = Path(manifest_path).resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = validate_manifest(json.loads(manifest_bytes.decode("utf-8")))
    verify_manifest_committed(manifest_path, manifest_bytes)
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
    package_report = None
    if "packaged_build_files" in manifest["reference"]:
        package_report = verify_build_files(Path(bench_path).resolve().parent,
                                            manifest["reference"]["packaged_build_files"])
        if package_report["status"] != "pass":
            failures = [item["path"] for item in package_report["files"] if item["status"] != "pass"]
            raise ValueError("packaged build file verification failed: %s" % failures)
    inventory = host_inventory(bench_path)
    if package_report is not None:
        inventory["packaged_build_files"] = package_report
    if not inventory.get("project_git_commit"):
        raise ValueError("could not verify the project Git commit")
    if not inventory.get("project_worktree_clean"):
        raise ValueError("project worktree must be clean before running a preregistered benchmark")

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
    write_json(run_dir / "host-inventory.json", inventory)

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    deadline = time.monotonic() + float(manifest["budget"]["max_minutes"]) * 60
    results = []
    stored_output_bytes = 0
    summary = {
        "schema": "synapse-benchmark-run/0.2",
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
        "raw_output_budget_bytes": manifest["budget"]["max_output_bytes"],
        "raw_output_bytes_stored": stored_output_bytes,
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

        stdout_bytes = as_bytes(stdout)
        stderr_bytes = as_bytes(stderr)
        process_status = status
        output_size = len(stdout_bytes) + len(stderr_bytes)
        if stored_output_bytes + output_size > manifest["budget"]["max_output_bytes"]:
            status = "output_budget_exceeded"
            stdout_metadata = {
                "sha256": hashlib.sha256(stdout_bytes).hexdigest(),
                "bytes": len(stdout_bytes),
                "stored": False,
            }
            stderr_metadata = {
                "sha256": hashlib.sha256(stderr_bytes).hexdigest(),
                "bytes": len(stderr_bytes),
                "stored": False,
            }
        else:
            stem = "%03d-%s" % (index, re.sub(r"[^A-Za-z0-9_.-]", "_", command["id"]))
            stdout_path = run_dir / (stem + ".stdout.txt")
            stderr_path = run_dir / (stem + ".stderr.txt")
            stdout_path.write_bytes(stdout_bytes)
            stderr_path.write_bytes(stderr_bytes)
            stored_output_bytes += output_size
            stdout_metadata = {
                "path": stdout_path.name,
                "sha256": sha256_file(stdout_path),
                "bytes": len(stdout_bytes),
                "stored": True,
            }
            stderr_metadata = {
                "path": stderr_path.name,
                "sha256": sha256_file(stderr_path),
                "bytes": len(stderr_bytes),
                "stored": True,
            }
        results.append({
            "id": command["id"],
            "cell": command["cell"],
            "backend": command["backend"],
            "phase": command["phase"],
            "llama_bench_repetitions": 1 if command["phase"] == "warmup" else manifest["protocol"]["repetitions"],
            "status": status,
            "process_status": process_status,
            "argv": argv,
            "started_utc": start,
            "elapsed_seconds": time.monotonic() - before,
            "returncode": returncode,
            "stdout": stdout_metadata,
            "stderr": stderr_metadata,
        })
        summary["commands"] = results
        summary["status"] = "running"
        summary["raw_output_bytes_stored"] = stored_output_bytes
        write_json(run_dir / "run.json", summary)
        if status != "complete":
            pending_status = (
                "not_started_after_output_budget" if status == "output_budget_exceeded"
                else "not_started_after_previous_interruption"
            )
            for pending in manifest["commands"][index:]:
                results.append({
                    "id": pending["id"],
                    "cell": pending["cell"],
                    "backend": pending["backend"],
                    "phase": pending["phase"],
                    "status": pending_status,
                })
            break

    all_complete = len(results) == len(manifest["commands"]) and all(item.get("status") == "complete" for item in results)
    summary["status"] = "complete" if all_complete else "partial"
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
