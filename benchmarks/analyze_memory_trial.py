"""Analyze declared per-process memory trials without inferring hardware traffic."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from benchmarks.memory_reference_analysis import bandwidth, dependent_latency
from benchmarks.verify_captured_run import _decode_json


def analyze_memory_trial(document):
    """Return a descriptive report for one declared process and its samples."""
    if not isinstance(document, dict) or document.get("schema") != "synapse-memory-trial/0.1":
        raise ValueError("unsupported memory trial schema")
    for key in ("configuration_id", "invocation_id", "boundary"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ValueError("%s must be a non-empty string" % key)
    digest = document.get("manifest_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")
    operation = document.get("operation")
    if operation not in ("streaming", "dependent-hop"):
        raise ValueError("unsupported operation")
    expected = document.get("expected_samples")
    if type(expected) is not int or expected < 1:
        raise ValueError("expected_samples must be a positive integer")
    status = document.get("process_status")
    if status not in ("complete", "partial", "failed"):
        raise ValueError("invalid process status")
    samples = document.get("samples")
    if not isinstance(samples, list) or len(samples) > expected:
        raise ValueError("samples must be an array no longer than expected_samples")
    reports, values = [], []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict) or type(sample.get("index")) is not int or sample["index"] != index:
            raise ValueError("sample indices must be consecutive and ordered from 1")
        correctness = sample.get("correctness_status")
        if correctness not in ("pass", "fail", "missing"):
            raise ValueError("invalid correctness_status")
        item = {"index": index, "correctness_status": correctness, "status": None, "result": None}
        if correctness != "pass":
            item["status"] = "failed" if correctness == "fail" else "missing"
        else:
            if operation == "streaming":
                result = bandwidth(document.get("read_bytes"), document.get("write_bytes"), sample.get("elapsed_seconds"))
                value_key = "combined_gb_per_second"
            else:
                result = dependent_latency(document.get("hops"), sample.get("elapsed_seconds"))
                value_key = "nanoseconds_per_hop"
            item["status"], item["result"] = result["status"], result
            if result["status"] == "ok":
                values.append(result[value_key])
        reports.append(item)
    missing_tail = expected - len(samples)
    missing_rows = [item["index"] for item in reports if item["status"] == "missing"]
    missing_count = missing_tail + len(missing_rows)
    first_missing = missing_rows[0] if missing_rows else (len(samples) + 1 if missing_tail else None)
    complete = status == "complete" and not missing_count and all(item["status"] == "ok" for item in reports)
    values.sort()
    midpoint = len(values) // 2
    median = values[midpoint] if values else None
    if values and len(values) % 2 == 0:
        lower = values[midpoint - 1]
        median = lower + (median - lower) / 2
    return {"schema": "synapse-memory-trial-analysis/0.1", "status": "complete" if complete else "incomplete",
            "scientific_acceptance": "unverified", "configuration_id": document["configuration_id"],
            "invocation_id": document["invocation_id"], "manifest_sha256": digest,
            "boundary": document["boundary"], "operation": operation, "process_status": status,
            "expected_samples": expected, "observed_samples": len(samples), "missing_samples": missing_count,
            "first_missing_index": first_missing,
            "samples": reports, "summary": {"valid_samples": len(values),
                "median": median,
                "min": min(values) if values else None, "max": max(values) if values else None,
                "units": "decimal GB/s" if operation == "streaming" else "ns/hop"},
            "limitations": ["One process only; no cross-process pooling or scientific acceptance.",
                            "Declared algorithmic work does not establish hardware traffic or residency."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit 0 for complete, 1 for incomplete, 2 for invalid input; none certifies scientific acceptance.")
    parser.add_argument("file", help="UTF-8 JSON memory trial")
    args = parser.parse_args(argv)
    try:
        raw = Path(args.file).read_bytes()
        document = _decode_json(raw, "memory trial")
        report = analyze_memory_trial(document)
        report["input_sha256"] = hashlib.sha256(raw).hexdigest()
        output = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, UnicodeError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(output)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
