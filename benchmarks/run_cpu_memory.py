#!/usr/bin/env python3
"""Run one frozen CPU memory configuration; capture is not scientific acceptance."""

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath

from benchmarks.normalize_cpu_chase_capture import normalize_cpu_chase_capture, validate_chase_configuration
from benchmarks.normalize_cpu_memory_capture import declared_cpu_affinity, normalize_cpu_capture
from benchmarks.run_frozen_matrix import ROOT, as_bytes, sha256_file, verify_manifest_committed, write_json
from benchmarks.verify_captured_run import _decode_json
from benchmarks.verify_memory_trial import verify_memory_trial
from benchmarks.windows_cache_topology import describe_logical_cpu


def windows_topology_source(reference):
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("Windows topology reference requires path and sha256")
    source = reference["path"]
    if not isinstance(source, str) or not source or ":" in source or Path(source).anchor or PureWindowsPath(source).anchor:
        raise ValueError("Windows topology snapshot requires a repository-relative path")
    if ".." in PureWindowsPath(source).parts or ".." in Path(source).parts:
        raise ValueError("Windows topology snapshot path cannot traverse parent directories")
    return source


def windows_topology_receipt(raw, reference, affinity):
    """Check a registered inventory snapshot and extract the affinity target's description."""
    windows_topology_source(reference)
    if affinity is None or affinity["platform"] != "windows":
        raise ValueError("Windows topology reference requires a Windows affinity declaration")
    digest = hashlib.sha256(raw).hexdigest()
    if reference["sha256"] != digest:
        raise ValueError("Windows topology snapshot hash mismatch")
    snapshot = _decode_json(raw, "Windows topology snapshot")
    return {"sha256": digest, "path": "windows-topology.json",
            "target": describe_logical_cpu(snapshot, affinity["group"], affinity["cpu"])}


def collector_argv(collector, entry, budget):
    """Construct the registered collector command without inspecting the host."""
    affinity = declared_cpu_affinity(entry)
    if entry["operation"] == "streaming":
        argv = [str(collector), "--elements", str(entry["read_bytes"] // 8), "--samples", str(entry["expected_samples"]),
                "--max-bytes", str(budget["max_allocation_bytes"]), "--max-read-bytes", str(budget["max_read_bytes"])]
    elif entry["operation"] == "dependent-hop":
        argv = [str(collector), "--nodes", str(entry["nodes"]), "--hops", str(entry["hops"]),
                "--samples", str(entry["expected_samples"]), "--seed", entry["seed"], "--start", entry["start"],
                "--max-payload-bytes", str(budget["max_payload_bytes"]), "--max-total-hops", str(budget["max_total_hops"])]
    else:
        raise ValueError("unsupported CPU memory operation")
    if affinity is not None:
        argv.extend(["--affinity-cpu", str(affinity["cpu"])])
        if "group" in affinity:
            argv.extend(["--affinity-group", str(affinity["group"])])
    return argv


def normalize_registered_cpu_capture(manifest_path, raw_path, configuration_id, invocation_id, *, returncode, operation):
    if operation == "streaming":
        normalizer = normalize_cpu_capture
    elif operation == "dependent-hop":
        normalizer = normalize_cpu_chase_capture
    else:
        raise ValueError("unsupported CPU memory operation")
    return normalizer(manifest_path, raw_path, configuration_id, invocation_id, returncode=returncode)


def validate_cpu_memory_manifest(manifest):
    """Validate the launcher's host-independent manifest requirements."""
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-memory-manifest/0.1" or manifest.get("status") != "preregistered":
        raise ValueError("preregistered memory manifest required")
    for key, pattern in (("iteration_id", r"I-[0-9]{4}"), ("question_id", r"Q-[0-9]{4}")):
        if not isinstance(manifest.get(key), str) or not re.fullmatch(pattern, manifest[key]):
            raise ValueError("invalid %s" % key)
    reference, budget, entries = manifest.get("reference"), manifest.get("budget"), manifest.get("configurations")
    if not isinstance(reference, dict) or not isinstance(budget, dict) or not isinstance(entries, list) or not entries:
        raise ValueError("reference, budget and configurations required")
    expected_hash = reference.get("collector_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("collector SHA-256 required")
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("configuration must be an object")
    operation = entries[0].get("operation")
    if operation not in ("streaming", "dependent-hop") or any(entry.get("operation") != operation for entry in entries):
        raise ValueError("one supported homogeneous operation is required")
    budget_keys = ("max_allocation_bytes", "max_read_bytes") if operation == "streaming" else ("max_payload_bytes", "max_total_hops")
    for key in (*budget_keys, "max_output_bytes"):
        if type(budget.get(key)) is not int or budget[key] < 1:
            raise ValueError("%s must be a positive integer" % key)
    seconds = budget.get("max_seconds")
    try:
        valid_seconds = not isinstance(seconds, bool) and isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0
    except OverflowError:
        valid_seconds = False
    if not valid_seconds:
        raise ValueError("max_seconds must be finite and positive")
    config_ids, invocation_ids = set(), set()
    for entry in entries:
        for key in ("configuration_id", "invocation_id", "boundary"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError("configuration identity and boundary required")
        if entry["configuration_id"] in config_ids or entry["invocation_id"] in invocation_ids:
            raise ValueError("configuration and invocation IDs must be unique")
        config_ids.add(entry["configuration_id"])
        invocation_ids.add(entry["invocation_id"])
        samples = entry.get("expected_samples")
        if operation == "streaming":
            count, writes = entry.get("read_bytes"), entry.get("write_bytes")
            if (type(count) is not int or count < 8 or count % 8 or type(writes) is not int or writes != 0
                    or type(samples) is not int or samples < 1 or count > budget["max_allocation_bytes"]
                    or count * samples > budget["max_read_bytes"] or budget["max_allocation_bytes"] > 1073741824 or samples > 10000):
                raise ValueError("configuration exceeds collector work limits")
        else:
            counts = validate_chase_configuration(entry)
            if any(counts[key] != budget[key] for key in budget_keys):
                raise ValueError("configuration and manifest dependent-hop work caps differ")
        provenance = entry.get("provenance")
        if not isinstance(provenance, dict) or any(not isinstance(provenance.get(k), str) or not provenance[k].strip()
                                                   for k in ("kernel", "device", "footprint", "placement")):
            raise ValueError("configuration provenance declarations required")
        declared_cpu_affinity(entry)
        if type(entry.get("position_checks", False)) is not bool:
            raise ValueError("position_checks declaration must be boolean")
    return reference, budget, entries


def run_cpu_memory(manifest_path, collector_path, configuration_id, invocation_id, output_root):
    manifest_path = Path(manifest_path).resolve()
    manifest_raw = manifest_path.read_bytes()
    manifest = _decode_json(manifest_raw, "memory manifest")
    reference, budget, entries = validate_cpu_memory_manifest(manifest)
    expected_hash, seconds = reference["collector_sha256"], budget["max_seconds"]
    selected = [entry for entry in entries if entry["configuration_id"] == configuration_id and entry["invocation_id"] == invocation_id]
    if len(selected) != 1:
        raise ValueError("selected configuration/invocation not found")
    entry = selected[0]
    affinity = declared_cpu_affinity(entry)
    if affinity is not None and affinity["platform"] != {"win32": "windows", "linux": "linux"}.get(sys.platform):
        raise ValueError("registered affinity platform differs from the current host")
    verify_manifest_committed(manifest_path, manifest_raw)
    topology, topology_raw = None, None
    if "windows_topology" in reference:
        topology_reference = reference["windows_topology"]
        source = windows_topology_source(topology_reference)
        topology_path = (ROOT / source).resolve(strict=True)
        if ROOT.resolve() not in topology_path.parents:
            raise ValueError("Windows topology snapshot must stay inside the repository")
        topology_raw = topology_path.read_bytes()
        topology = windows_topology_receipt(topology_raw, topology_reference, affinity)
    collector = Path(collector_path).resolve(strict=True)
    if not collector.is_file() or sha256_file(collector) != expected_hash:
        raise ValueError("collector hash mismatch")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
    if head.returncode != 0 or not head.stdout.strip() or status.returncode != 0 or status.stdout.strip():
        raise ValueError("identifiable HEAD and clean worktree required")
    allowed = (ROOT / "dist" / "synapse").resolve()
    output_root = Path(output_root)
    output_root = (ROOT / output_root).resolve() if not output_root.is_absolute() else output_root.resolve()
    if output_root != allowed and allowed not in output_root.parents:
        raise ValueError("output must stay under dist/synapse")
    if manifest_path.read_bytes() != manifest_raw or sha256_file(collector) != expected_hash:
        raise ValueError("manifest or collector changed before capture")
    digest = hashlib.sha256(manifest_raw).hexdigest()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + digest[:12]
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_bytes(manifest_raw)
    if topology is not None:
        (run_dir / topology["path"]).write_bytes(topology_raw)
    argv = collector_argv(collector, entry, budget)
    work_limit = ("The allocation and read caps cover the data buffer and declared timed kernel reads."
                  if entry["operation"] == "streaming" else
                  "The payload and hop caps cover planned logical buffers and declared timed hops, not process RSS.")
    summary = {"schema": "synapse-cpu-memory-run/0.1", "status": "running", "scientific_acceptance": "unverified",
               "run_id": run_id,
               "manifest_sha256": digest, "collector_sha256": expected_hash, "project_git_commit": head.stdout.strip(),
               "configuration_id": configuration_id, "invocation_id": invocation_id, "argv": argv,
               "limitations": ["Output is buffered in process memory until exit; output cap does not bound peak memory.",
                               work_limit,
                               "Capture does not prove placement or build provenance."]}
    if topology is not None:
        summary["windows_topology"] = topology
    write_json(run_dir / "run.json", summary)
    before = time.monotonic()
    try:
        proc = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=seconds, check=False)
        stdout, stderr, code = as_bytes(proc.stdout), as_bytes(proc.stderr), proc.returncode
        process_status = "complete" if code == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        stdout, stderr, code, process_status = as_bytes(exc.stdout), as_bytes(exc.stderr), None, "timed_out"
    except OSError as exc:
        stdout, stderr, code, process_status = b"", str(exc).encode("utf-8", errors="replace"), None, "spawn_failed"
    summary.update(process_status=process_status, returncode=code, elapsed_seconds=time.monotonic() - before)
    total = len(stdout) + len(stderr)
    for name, data in (("stdout", stdout), ("stderr", stderr)):
        metadata = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "stored": total <= budget["max_output_bytes"]}
        if metadata["stored"]:
            metadata["path"] = name + ".txt"
            (run_dir / metadata["path"]).write_bytes(data)
        summary[name] = metadata
    summary["status"] = "partial"
    if total > budget["max_output_bytes"]:
        summary["normalization_error"] = "output budget exceeded; raw streams not retained"
    else:
        try:
            trial = normalize_registered_cpu_capture(run_dir / "manifest.json", run_dir / "stdout.txt", configuration_id,
                                                     invocation_id, returncode=code, operation=entry["operation"])
            write_json(run_dir / "trial.json", trial)
            review = verify_memory_trial(run_dir / "manifest.json", run_dir / "trial.json")
            write_json(run_dir / "verification.json", review)
            summary["status"] = "complete" if process_status == "complete" and review["status"] == "complete" else "partial"
        except (OSError, ValueError, TypeError) as exc:
            summary["normalization_error"] = str(exc)
    write_json(run_dir / "run.json", summary)
    return run_dir, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="committed preregistered memory manifest")
    parser.add_argument("--collector", required=True, help="pinned CPU collector executable")
    parser.add_argument("--configuration-id", required=True)
    parser.add_argument("--invocation-id", required=True)
    parser.add_argument("--output-root", default="dist/synapse/cpu-memory")
    args = parser.parse_args(argv)
    try:
        run_dir, summary = run_cpu_memory(args.manifest, args.collector, args.configuration_id,
                                          args.invocation_id, args.output_root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"run_dir": str(run_dir), "status": summary["status"],
                      "scientific_acceptance": summary["scientific_acceptance"]}, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
