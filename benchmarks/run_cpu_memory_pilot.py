"""Run a registered CPU pilot sequentially with a local declared-order journal."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from benchmarks.plan_cpu_memory_pilot import plan_cpu_memory_pilot
from benchmarks.run_cpu_memory import run_cpu_memory
from benchmarks.run_frozen_matrix import ROOT, verify_manifest_committed
from benchmarks.verify_captured_run import _decode_json, _direct_file


def _project_head():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("could not read project Git commit before timeout") from exc
    head = result.stdout.strip()
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("a full lowercase project Git commit is required")
    return head


def _write_journal(path, journal):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(journal, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def run_cpu_memory_pilot(manifest_path, collector_path, output_dir):
    manifest_path = Path(manifest_path).resolve()
    frozen = manifest_path.read_bytes()
    plan = plan_cpu_memory_pilot(manifest_path)
    digest = hashlib.sha256(frozen).hexdigest()
    if plan["manifest_sha256"] != digest:
        raise ValueError("manifest changed while planning")
    verify_manifest_committed(manifest_path, frozen)
    head = _project_head()
    allowed = (ROOT / "dist" / "synapse").resolve()
    output = Path(output_dir)
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    if output == allowed or allowed not in output.parents:
        raise ValueError("fresh pilot directory must be under dist/synapse")
    output.mkdir(parents=True, exist_ok=False)
    journal_path = output / "journal.json"
    journal = {"schema": "synapse-cpu-memory-pilot-journal/0.1", "manifest_sha256": digest,
               "project_git_commit": head, "events": []}
    _write_journal(journal_path, journal)
    attempted, error, last = 0, None, -1
    origin = time.perf_counter_ns()

    def event_time():
        nonlocal last
        current = time.perf_counter_ns() - origin
        if current <= last:
            raise ValueError("monotonic journal clock did not advance")
        last = current
        return current

    for row in plan["rows"]:
        try:
            if manifest_path.read_bytes() != frozen:
                raise ValueError("manifest changed before slot")
            verify_manifest_committed(manifest_path, frozen)
            if _project_head() != head:
                raise ValueError("project Git HEAD changed before slot")
            journal["events"].append({"slot": row["slot"], "event": "start", "elapsed_ns": event_time()})
            _write_journal(journal_path, journal)
            attempted += 1
            try:
                run_dir, summary = run_cpu_memory(manifest_path, collector_path, row["configuration_id"],
                                                  row["invocation_id"], output)
                run_dir = Path(run_dir).resolve(strict=True)
                if run_dir.parent != output or not run_dir.is_dir():
                    raise ValueError("launcher run directory must be a direct child of pilot directory")
                receipt = _direct_file(run_dir, "run.json").read_bytes()
                recorded = _decode_json(receipt, "run receipt")
                if not isinstance(summary, dict) or not isinstance(recorded, dict):
                    raise ValueError("launcher summary and receipt must be objects")
                run_id = summary.get("run_id")
                if not isinstance(run_id, str) or not run_id.strip():
                    raise ValueError("launcher returned no run ID")
                expected = {"manifest_sha256": digest, "configuration_id": row["configuration_id"],
                            "invocation_id": row["invocation_id"], "run_id": run_id, "project_git_commit": head}
                if (any(summary.get(key) != value or recorded.get(key) != value for key, value in expected.items())
                        or summary.get("status") not in ("complete", "partial")
                        or recorded.get("status") != summary["status"]):
                    raise ValueError("launcher summary or receipt identity/status mismatch")
                finish = {"run_id": run_id, "outcome": "returned", "receipt_sha256": hashlib.sha256(receipt).hexdigest()}
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                finish = {"run_id": None, "outcome": "failed", "receipt_sha256": None, "reason": error}
                summary = None
            journal["events"].append({"slot": row["slot"], "event": "finish", "elapsed_ns": event_time(), **finish})
            _write_journal(journal_path, journal)
            if error is not None or not isinstance(summary, dict) or summary.get("status") != "complete":
                if error is None:
                    error = "launcher returned a partial capture"
                break
        except Exception as exc:
            error = str(exc)
            break
    return {"journal_path": str(journal_path), "attempted_slots": attempted,
            "complete": attempted == 4 and error is None, "reason": error,
            "scientific_acceptance": "unverified"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--collector", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        result = run_cpu_memory_pilot(args.manifest, args.collector, args.output_dir)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
