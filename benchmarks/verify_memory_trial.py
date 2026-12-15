"""Bind a captured memory trial to one manifest entry without certifying evidence."""

import hashlib
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.normalize_cpu_memory_capture import validate_position_checks
from benchmarks.verify_captured_run import _decode_json


def _same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def verify_memory_trial(manifest_path, trial_path):
    """Verify exact captured identity and return a descriptive, unverified report."""
    manifest_raw = Path(manifest_path).read_bytes()
    trial_raw = Path(trial_path).read_bytes()
    manifest = _decode_json(manifest_raw, "memory manifest")
    trial = _decode_json(trial_raw, "memory trial")
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-memory-manifest/0.1":
        raise ValueError("unsupported memory manifest schema")
    entries = manifest.get("configurations")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest configurations must be a non-empty ordered list")
    seen_config, seen_invocation = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("configuration must be an object")
        for field in ("configuration_id", "invocation_id", "boundary"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError("configuration %s must be non-empty" % field)
        if entry["configuration_id"] in seen_config or entry["invocation_id"] in seen_invocation:
            raise ValueError("configuration and invocation IDs must be unique")
        seen_config.add(entry["configuration_id"])
        seen_invocation.add(entry["invocation_id"])
        if type(entry.get("expected_samples")) is not int or entry["expected_samples"] < 1:
            raise ValueError("expected_samples must be a positive integer")
        operation = entry.get("operation")
        if operation == "streaming":
            if (any(type(entry.get(key)) is not int or entry[key] < 0 for key in ("read_bytes", "write_bytes"))
                    or entry["read_bytes"] + entry["write_bytes"] == 0):
                raise ValueError("streaming requires non-negative integer byte counts with positive total")
        elif operation == "dependent-hop":
            if type(entry.get("hops")) is not int or entry["hops"] < 1:
                raise ValueError("dependent-hop requires positive integer hops")
        else:
            raise ValueError("unsupported operation")
        provenance = entry.get("provenance")
        if not isinstance(provenance, dict) or any(
            not isinstance(provenance.get(key), str) or not provenance[key].strip()
            for key in ("kernel", "device", "footprint", "placement")
        ):
            raise ValueError("provenance needs kernel, device, footprint and placement strings")
    if not isinstance(trial, dict):
        raise ValueError("trial must be an object")
    digest = hashlib.sha256(manifest_raw).hexdigest()
    if trial.get("manifest_sha256") != digest:
        raise ValueError("trial manifest hash does not match exact manifest bytes")
    matches = [entry for entry in entries if entry["invocation_id"] == trial.get("invocation_id")]
    if len(matches) != 1:
        raise ValueError("trial invocation must match one manifest configuration")
    entry = matches[0]
    fields = ["configuration_id", "invocation_id", "operation", "boundary", "expected_samples", "provenance"]
    fields += ["read_bytes", "write_bytes"] if entry["operation"] == "streaming" else ["hops"]
    if any(field not in trial or not _same(trial[field], entry[field]) for field in fields):
        raise ValueError("trial configuration differs from manifest")
    validate_position_checks(entry, trial)
    analysis = analyze_memory_trial(trial)
    return {"schema": "synapse-memory-trial-verification/0.1", "status": analysis["status"],
            "scientific_acceptance": "unverified", "manifest_sha256": digest,
            "trial_sha256": hashlib.sha256(trial_raw).hexdigest(), "analysis": analysis,
            "limitations": ["Matching declared metadata does not establish hardware provenance, placement or correctness."]}
