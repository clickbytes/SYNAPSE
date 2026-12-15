"""Bind dependent-hop CPU output to a declaration and check terminal indices."""

import hashlib
import math
from pathlib import Path

from benchmarks.memory_chase_oracle import (
    CYCLE_ALGORITHM, MAX_PAYLOAD_BYTES, MAX_SAMPLES, MAX_TOTAL_HOPS, expected_terminal,
)
from benchmarks.memory_reference_analysis import dependent_latency
from benchmarks.normalize_cpu_memory_capture import declared_cpu_affinity
from benchmarks.verify_captured_run import _decode_json


def _uint64(value):
    if (not isinstance(value, str) or not 1 <= len(value) <= 20 or not value.isascii()
            or not value.isdecimal() or (len(value) > 1 and value[0] == "0")
            or int(value) >= 1 << 64):
        raise ValueError("invalid canonical uint64 decimal string")
    return int(value)


def validate_chase_configuration(entry):
    """Return the declared work counts after checking the chase collector limits."""
    if any(field in entry for field in ("read_bytes", "write_bytes", "position_checks")):
        raise ValueError("dependent-hop configuration cannot declare streaming work or position checks")
    counts = {key: entry.get(key) for key in ("nodes", "hops", "expected_samples", "max_payload_bytes", "max_total_hops")}
    if any(type(value) is not int or value < 1 for value in counts.values()):
        raise ValueError("chase work counts must be positive integers")
    nodes, hops, expected = (counts[key] for key in ("nodes", "hops", "expected_samples"))
    if (nodes < 2 or hops % nodes == 0 or expected > MAX_SAMPLES
            or counts["max_total_hops"] > MAX_TOTAL_HOPS or hops * expected > counts["max_total_hops"]
            or not max(16 * nodes, 8 * nodes + 16 * expected) <= counts["max_payload_bytes"] <= MAX_PAYLOAD_BYTES):
        raise ValueError("invalid or over-budget workload")
    _uint64(entry.get("seed"))
    if _uint64(entry.get("start")) >= nodes or entry.get("cycle_algorithm") != CYCLE_ALGORITHM:
        raise ValueError("invalid chase start or cycle algorithm")
    return counts


def normalize_cpu_chase_capture(manifest_path, raw_path, configuration_id, invocation_id, *, returncode):
    """Normalize declared results offline without evidence of execution or placement."""
    manifest_bytes = Path(manifest_path).read_bytes()
    raw_bytes = Path(raw_path).read_bytes()
    manifest = _decode_json(manifest_bytes, "memory manifest")
    raw = _decode_json(raw_bytes, "CPU chase collector output")
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-memory-manifest/0.1":
        raise ValueError("unsupported memory manifest")
    entries = manifest.get("configurations")
    if not isinstance(entries, list) or not entries or not all(isinstance(item, dict) for item in entries):
        raise ValueError("manifest configurations must be a non-empty object list")
    for field in ("configuration_id", "invocation_id"):
        values = [entry.get(field) for entry in entries]
        if not all(isinstance(value, str) and value.strip() for value in values) or len(set(values)) != len(values):
            raise ValueError("manifest identifiers must be unique non-empty strings")
    matches = [entry for entry in entries if entry["configuration_id"] == configuration_id
               and entry["invocation_id"] == invocation_id]
    if len(matches) != 1:
        raise ValueError("configuration and invocation must match one entry")
    entry = matches[0]
    if entry.get("operation") != "dependent-hop" or not isinstance(entry.get("boundary"), str) or not entry["boundary"].strip():
        raise ValueError("configuration requires a dependent-hop boundary")
    provenance = entry.get("provenance")
    if not isinstance(provenance, dict) or any(not isinstance(provenance.get(key), str) or not provenance[key].strip()
                                               for key in ("kernel", "device", "footprint", "placement")):
        raise ValueError("configuration needs declared provenance")
    if not isinstance(raw, dict) or raw.get("schema") != "synapse-memory-cpu-chase-raw/0.1":
        raise ValueError("unsupported CPU chase collector output")
    status = raw.get("process_status")
    if (status not in ("complete", "partial") or raw.get("scientific_acceptance") != "unverified"
            or (returncode is not None and type(returncode) is not int)):
        raise ValueError("invalid process status, scientific acceptance or return code")

    counts = validate_chase_configuration(entry)
    for field, value in counts.items():
        observed = raw.get("requested_samples" if field == "expected_samples" else field)
        if type(observed) is not int or observed != value:
            raise ValueError(f"collector {field} differs from manifest")
    nodes, hops, expected = (counts[key] for key in ("nodes", "hops", "expected_samples"))
    for field in ("seed", "start"):
        if _uint64(entry.get(field)) != _uint64(raw.get(field)):
            raise ValueError(f"collector {field} differs from manifest")
    if raw.get("cycle_algorithm") != CYCLE_ALGORITHM or raw.get("oracle_coverage") != "validated-single-cycle-order":
        raise ValueError("unsupported cycle algorithm or collector oracle")

    affinity = declared_cpu_affinity(entry)
    observed_affinity = raw.get("affinity")
    if affinity is None and "affinity" in raw:
        raise ValueError("collector reported unregistered affinity")
    if affinity is not None:
        if (not isinstance(observed_affinity, dict) or observed_affinity.get("verified_before") is not True
                or type(observed_affinity.get("verified_after")) is not bool
                or declared_cpu_affinity({"affinity": {key: observed_affinity.get(key) for key in affinity}}) != affinity
                or set(observed_affinity) != set(affinity) | {"verified_before", "verified_after"}
                or (status == "complete" and not observed_affinity["verified_after"])):
            raise ValueError("collector affinity evidence differs from the declared logical CPU")

    claimed_terminal = _uint64(raw.get("expected_terminal"))
    source_samples = raw.get("samples")
    if not isinstance(source_samples, list) or not 1 <= len(source_samples) <= expected:
        raise ValueError("invalid collector samples")
    terminal = expected_terminal(nodes, int(entry["seed"]), int(entry["start"]), hops)
    if claimed_terminal != terminal:
        raise ValueError("collector terminal differs from independently reconstructed cycle order")
    samples = []
    invalid_sample = False
    for index, sample in enumerate(source_samples, start=1):
        if (invalid_sample or not isinstance(sample, dict)
                or type(sample.get("index")) is not int or sample["index"] != index):
            raise ValueError("collector samples must have consecutive indices and stop on failure")
        observed = _uint64(sample.get("terminal"))
        matches_expected = observed == terminal
        if sample.get("terminal_matches") is not matches_expected:
            raise ValueError("collector terminal flag contradicts observed terminal")
        elapsed = sample.get("elapsed_seconds")
        if "elapsed_seconds" not in sample or (elapsed is not None and type(elapsed) not in (int, float)):
            raise ValueError("collector elapsed_seconds must be numeric or null")
        if type(elapsed) is float and not math.isfinite(elapsed):
            raise ValueError("collector must encode nonfinite elapsed_seconds as null")
        valid_elapsed = dependent_latency(hops, elapsed)["status"] == "ok"
        invalid_sample = not matches_expected or not valid_elapsed
        samples.append({"index": index, "elapsed_seconds": elapsed,
                        "correctness_status": "pass" if matches_expected else "fail"})
    if status == "complete" and (invalid_sample or len(samples) != expected):
        raise ValueError("complete collector output contradicts its samples")

    trial = {"schema": "synapse-memory-trial/0.1", "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
             "raw_capture_sha256": hashlib.sha256(raw_bytes).hexdigest(), "configuration_id": configuration_id,
             "invocation_id": invocation_id, "operation": "dependent-hop", "boundary": entry["boundary"],
             "provenance": provenance, "process_status": "complete" if status == "complete" and returncode == 0 else "partial",
             "collector_returncode_reported": returncode, "samples": samples, "scientific_acceptance": "unverified",
             "cycle_algorithm": CYCLE_ALGORITHM, "seed": entry["seed"], "start": entry["start"],
             "expected_terminal": str(terminal), **counts}
    if affinity is not None:
        trial["affinity"] = observed_affinity
    return trial
