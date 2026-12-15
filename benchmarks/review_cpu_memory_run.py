"""Review retained CPU memory captures offline without certifying hardware evidence."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.normalize_cpu_memory_capture import declared_cpu_affinity
from benchmarks.run_cpu_memory import (
    collector_argv, normalize_registered_cpu_capture, validate_cpu_memory_manifest, windows_topology_receipt,
)
from benchmarks.verify_captured_run import _decode_json, _direct_file


def review_runs(directories):
    if not isinstance(directories, (list, tuple)) or not directories:
        raise ValueError("at least one run directory is required")
    reports = []
    seen = set()
    seen_attempts, seen_run_ids = set(), set()
    for directory in directories:
        item = {"directory": str(directory), "classification": "invalid", "reason": None,
                "manifest_sha256": None, "configuration_id": None, "invocation_id": None}
        reports.append(item)
        try:
            root = Path(directory).resolve(strict=True)
            if root in seen:
                raise ValueError("duplicate run directory")
            seen.add(root)
            manifest_path, run_path = _direct_file(root, "manifest.json"), _direct_file(root, "run.json")
            manifest_bytes, run_bytes = manifest_path.read_bytes(), run_path.read_bytes()
            item["receipt_sha256"] = hashlib.sha256(run_bytes).hexdigest()
            manifest = _decode_json(manifest_bytes, "manifest")
            run = _decode_json(run_bytes, "run")
            if isinstance(run, dict):
                item["project_git_commit"] = run.get("project_git_commit")
            if (not isinstance(manifest, dict) or manifest.get("schema") != "synapse-memory-manifest/0.1"
                    or manifest.get("status") != "preregistered" or not isinstance(run, dict)
                    or run.get("schema") != "synapse-cpu-memory-run/0.1"):
                raise ValueError("invalid manifest or run schema")
            digest = hashlib.sha256(manifest_bytes).hexdigest()
            item["manifest_sha256"] = digest
            item["configuration_id"], item["invocation_id"] = run.get("configuration_id"), run.get("invocation_id")
            configuration, invocation = item["configuration_id"], item["invocation_id"]
            entries = manifest.get("configurations")
            if (not isinstance(configuration, str) or not configuration.strip()
                    or not isinstance(invocation, str) or not invocation.strip() or not isinstance(entries, list)):
                raise ValueError("run identity does not match one manifest configuration")
            matches = [entry for entry in entries if isinstance(entry, dict)
                       and entry.get("configuration_id") == configuration and entry.get("invocation_id") == invocation]
            if len(matches) != 1:
                raise ValueError("run identity does not match one manifest configuration")
            operation = matches[0].get("operation")
            if operation not in ("streaming", "dependent-hop") or any(
                not isinstance(entry, dict) or entry.get("operation") != operation for entry in entries
            ):
                raise ValueError("unexpected or mixed CPU memory operation")
            if "run_id" in run:
                validate_cpu_memory_manifest(manifest)
            elif operation == "dependent-hop":
                raise ValueError("dependent-hop receipt requires a run ID and collector arguments")
            if run.get("manifest_sha256") != digest:
                raise ValueError("manifest hash mismatch")
            collector_hash = run.get("collector_sha256")
            if (not isinstance(collector_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", collector_hash)
                    or not isinstance(manifest.get("reference"), dict)
                    or collector_hash != manifest["reference"].get("collector_sha256")):
                raise ValueError("collector hash declaration mismatch")
            manifest_reference = manifest["reference"]
            topology_path, topology_bytes = None, None
            if "windows_topology" in manifest_reference:
                topology_path = _direct_file(root, "windows-topology.json")
                topology_bytes = topology_path.read_bytes()
                topology = windows_topology_receipt(topology_bytes, manifest_reference["windows_topology"],
                                                   declared_cpu_affinity(matches[0]))
                if run.get("windows_topology") != topology:
                    raise ValueError("Windows topology receipt differs from registered snapshot")
                item["windows_topology"] = topology
            elif "windows_topology" in run:
                raise ValueError("Windows topology receipt is not registered")
            run_id = None
            if "run_id" in run:
                run_id = run["run_id"]
                if not isinstance(run_id, str) or not run_id.strip():
                    raise ValueError("invalid run ID")
                if run_id in seen_run_ids:
                    raise ValueError("duplicate run ID")
                if "argv" not in run:
                    raise ValueError("run ID requires collector arguments")
            if "argv" in run:
                argv = run["argv"]
                if (not isinstance(argv, list) or not argv or not isinstance(argv[0], str)
                        or not argv[0].strip() or argv != collector_argv(argv[0], matches[0], manifest["budget"])):
                    raise ValueError("collector arguments differ from registered configuration or budget")
            if run_id is not None:
                item["identity_verification"] = "declared run ID is unique in this review and arguments match the manifest"
            else:
                item["identity_verification"] = ("legacy receipt: run ID unavailable; "
                                                 + ("registered arguments checked" if "argv" in run else "collector arguments unavailable"))
            item["run_id"] = run_id
            attempt = hashlib.sha256(json.dumps(run, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
            if attempt in seen_attempts:
                raise ValueError("duplicate run metadata")
            status, process_status, code = run.get("status"), run.get("process_status"), run.get("returncode")
            if status == "running" and not any(field in run for field in ("process_status", "returncode", "stdout", "stderr")):
                if manifest_path.read_bytes() != manifest_bytes or run_path.read_bytes() != run_bytes:
                    raise ValueError("manifest or run changed during review")
                if topology_path is not None and topology_path.read_bytes() != topology_bytes:
                    raise ValueError("Windows topology snapshot changed during review")
                seen_attempts.add(attempt)
                if run_id is not None:
                    seen_run_ids.add(run_id)
                item.update(classification="partial", reason="capture has no final process receipt", analysis=None)
                continue
            if status not in ("complete", "partial") or process_status not in ("complete", "failed", "timed_out", "spawn_failed"):
                raise ValueError("invalid run or process status")
            if ((process_status == "complete" and (type(code) is not int or code != 0))
                    or (process_status == "failed" and (type(code) is not int or code == 0))
                    or (process_status in ("timed_out", "spawn_failed") and code is not None)
                    or (status == "complete" and process_status != "complete")):
                raise ValueError("run status conflicts with process exit")
            streams = {}
            omitted = []
            retained_bytes = 0
            output_cap = manifest["budget"]["max_output_bytes"] if run_id is not None else None
            for name in ("stdout", "stderr"):
                metadata = run.get(name)
                if (not isinstance(metadata, dict) or type(metadata.get("stored")) is not bool
                        or type(metadata.get("bytes")) is not int or metadata["bytes"] < 0
                        or not isinstance(metadata.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"])):
                    raise ValueError("invalid %s metadata" % name)
                if not metadata["stored"]:
                    omitted.append(name)
                    continue
                path = _direct_file(root, metadata.get("path"))
                if path in streams.values() or path in (manifest_path, run_path):
                    raise ValueError("reused artifact path")
                retained_bytes += metadata["bytes"]
                if output_cap is not None and retained_bytes > output_cap:
                    raise ValueError("retained streams exceed registered output limit")
                if path.stat().st_size != metadata["bytes"]:
                    raise ValueError("%s integrity mismatch" % name)
                streams[name] = path
                raw = path.read_bytes()
                if len(raw) != metadata["bytes"] or hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
                    raise ValueError("%s integrity mismatch" % name)
            analysis = None
            if omitted:
                cap = manifest.get("budget", {}).get("max_output_bytes") if isinstance(manifest.get("budget"), dict) else None
                if (status != "partial" or len(omitted) != 2 or type(cap) is not int or cap < 1
                        or run["stdout"]["bytes"] + run["stderr"]["bytes"] <= cap):
                    raise ValueError("unexpected omission of captured streams")
                item["reason"] = "reported output exceeds retention budget"
            else:
                try:
                    trial = normalize_registered_cpu_capture(manifest_path, streams["stdout"], configuration, invocation,
                                                             returncode=code, operation=operation)
                    analysis = analyze_memory_trial(trial)
                except ValueError as exc:
                    if status != "partial" or process_status == "complete":
                        raise
                    item["reason"] = "partial process output could not be normalized: %s" % exc
            if manifest_path.read_bytes() != manifest_bytes or run_path.read_bytes() != run_bytes:
                raise ValueError("manifest or run changed during review")
            if topology_path is not None and topology_path.read_bytes() != topology_bytes:
                raise ValueError("Windows topology snapshot changed during review")
            for name, path in streams.items():
                if hashlib.sha256(path.read_bytes()).hexdigest() != run[name]["sha256"]:
                    raise ValueError("%s changed during review" % name)
            if status == "complete" and (analysis is None or analysis["status"] != "complete"):
                raise ValueError("run claims completeness but raw output does not support it")
            seen_attempts.add(attempt)
            if run_id is not None:
                seen_run_ids.add(run_id)
            item["classification"] = status
            item["analysis"] = analysis
            if "stdout" in streams:
                item["stdout_sha256"] = run["stdout"]["sha256"]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            item["reason"] = str(exc)
    counts = Counter(item["classification"] for item in reports)
    receipts = [(item["manifest_sha256"], item["configuration_id"], item["invocation_id"], item["run_id"])
                for item in reports if item["classification"] != "invalid"]
    identities = Counter(receipt[:3] for receipt in receipts)
    declared_ids = Counter(receipt[:3] for receipt in receipts if receipt[3] is not None)
    return {"schema": "synapse-cpu-memory-review/0.1", "scientific_acceptance": "unverified",
            "counts": {key: counts[key] for key in ("complete", "partial", "invalid")}, "runs": reports,
            "repeated_invocations": [{"manifest_sha256": digest, "configuration_id": config,
                                      "invocation_id": invocation, "capture_count": count,
                                      "distinct_declared_run_ids": declared_ids[digest, config, invocation]}
                                     for (digest, config, invocation), count in identities.items() if count > 1],
            "limitations": ["Each run is reported separately; configurations are not pooled.",
                            "Legacy receipts may lack run IDs or collector arguments; distinct attempts without IDs cannot be established reliably.",
                            "Collector and Git identities come from the supplied declarations. Review does not inspect the executable, loaded modules, or Git tree.",
                            "Hashes and declared correctness do not establish physical execution or placement."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit 0 when a report is produced, including reports with invalid captures.")
    parser.add_argument("directories", nargs="+")
    args = parser.parse_args(argv)
    report = review_runs(args.directories)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
