"""Normalize CPU collector JSON offline; no execution provenance is established."""

import hashlib
import re
from pathlib import Path

from benchmarks.verify_captured_run import _decode_json


def declared_cpu_affinity(configuration):
    """Return the optional single-logical-CPU declaration for a CPU collector."""
    if "affinity" not in configuration:
        return None
    affinity = configuration["affinity"]
    if not isinstance(affinity, dict) or type(affinity.get("cpu")) is not int:
        raise ValueError("affinity requires a platform and integer logical CPU")
    if (affinity.get("platform") == "windows" and set(affinity) == {"platform", "cpu", "group"}
            and type(affinity["group"]) is int and 0 <= affinity["group"] <= 65535 and 0 <= affinity["cpu"] < 64):
        return affinity
    if (affinity.get("platform") == "linux" and set(affinity) == {"platform", "cpu"}
            and 0 <= affinity["cpu"] < 1024):
        return affinity
    raise ValueError("unsupported CPU affinity declaration")


def _expected_checksum(count):
    """Sum (i XOR constant) modulo 2^64 using per-bit population counts."""
    constant = 0x9e3779b97f4a7c15
    result = 0
    for bit in range(64):
        half = 1 << bit
        period = half << 1
        ones = (count // period) * half + max(0, count % period - half)
        if constant & half:
            ones = count - ones
        result = (result + ones * half) & ((1 << 64) - 1)
    return result


def validate_position_checks(entry, document):
    """Check declared final-buffer probes against the registered CPU read pattern."""
    required = entry.get("position_checks", False)
    if type(required) is not bool:
        raise ValueError("position_checks declaration must be boolean")
    if "position_checks" not in document:
        if required:
            raise ValueError("required position checks missing")
        return
    read_bytes = entry.get("read_bytes")
    if entry.get("operation") != "streaming" or type(read_bytes) is not int or read_bytes < 8 or read_bytes % 8:
        raise ValueError("position checks require a CPU streaming footprint in uint64 elements")
    elements = read_bytes // 8
    indices = sorted({0, (elements - 1) // 2, elements - 1})
    checks = document["position_checks"]
    if not isinstance(checks, list) or len(checks) != len(indices):
        raise ValueError("invalid position checks")
    for check, index in zip(checks, indices):
        if (not isinstance(check, dict) or set(check) != {"index", "value"}
                or type(check["index"]) is not int or check["index"] != index
                or check["value"] != str(index ^ 0x9e3779b97f4a7c15)):
            raise ValueError("invalid position checks")


def normalize_cpu_capture(manifest_path, raw_path, configuration_id, invocation_id, *, returncode):
    """Bind declared collector output to manifest; raises ValueError on structural mismatch."""
    manifest_raw = Path(manifest_path).read_bytes()
    raw_bytes = Path(raw_path).read_bytes()
    manifest = _decode_json(manifest_raw, "memory manifest")
    raw = _decode_json(raw_bytes, "CPU collector output")
    if not isinstance(manifest, dict) or manifest.get("schema") != "synapse-memory-manifest/0.1":
        raise ValueError("unsupported memory manifest")
    entries = manifest.get("configurations")
    if not isinstance(entries, list) or not entries or not all(isinstance(item, dict) for item in entries):
        raise ValueError("manifest configurations must be a non-empty object list")
    config_ids = [item.get("configuration_id") for item in entries]
    invocation_ids = [item.get("invocation_id") for item in entries]
    if (not all(isinstance(x, str) and x.strip() for x in config_ids + invocation_ids)
            or len(set(config_ids)) != len(config_ids) or len(set(invocation_ids)) != len(invocation_ids)):
        raise ValueError("manifest identifiers must be unique non-empty strings")
    matches = [item for item in entries if item["configuration_id"] == configuration_id and item["invocation_id"] == invocation_id]
    if len(matches) != 1:
        raise ValueError("configuration and invocation must match one entry")
    entry = matches[0]
    read_bytes, write_bytes, expected = entry.get("read_bytes"), entry.get("write_bytes"), entry.get("expected_samples")
    if (entry.get("operation") != "streaming" or type(read_bytes) is not int or read_bytes <= 0
            or read_bytes % 8 or type(write_bytes) is not int or write_bytes != 0
            or type(expected) is not int or expected < 1):
        raise ValueError("configuration must declare positive whole uint64 reads and no writes")
    if not isinstance(entry.get("boundary"), str) or not entry["boundary"].strip():
        raise ValueError("configuration needs a boundary")
    provenance = entry.get("provenance")
    if not isinstance(provenance, dict) or any(not isinstance(provenance.get(k), str) or not provenance[k].strip()
                                               for k in ("kernel", "device", "footprint", "placement")):
        raise ValueError("configuration needs declared provenance")
    if not isinstance(raw, dict) or raw.get("schema") != "synapse-memory-cpu-raw/draft":
        raise ValueError("unsupported CPU collector output")
    raw_status = raw.get("process_status")
    if raw_status not in ("complete", "partial"):
        raise ValueError("collector must report complete or partial process_status")
    affinity = declared_cpu_affinity(entry)
    observed_affinity = raw.get("affinity")
    if affinity is None and "affinity" in raw:
        raise ValueError("collector reported unregistered affinity")
    if affinity is not None:
        if (not isinstance(observed_affinity, dict) or type(observed_affinity.get("verified_after")) is not bool
                or type(observed_affinity.get("cpu")) is not int
                or ("group" in affinity and type(observed_affinity.get("group")) is not int)
                or observed_affinity != dict(affinity, verified_before=True,
                                             verified_after=observed_affinity["verified_after"])
                or observed_affinity["verified_before"] is not True):
            raise ValueError("collector affinity evidence differs from the declared logical CPU")
        if raw_status == "complete" and not observed_affinity["verified_after"]:
            raise ValueError("complete collector output requires matching affinity after sampling")
    if (type(raw.get("elements")) is not int or raw["elements"] != read_bytes // 8
            or type(raw.get("declared_read_bytes_per_sample")) is not int or raw["declared_read_bytes_per_sample"] != read_bytes
            or type(raw.get("requested_samples")) is not int or raw["requested_samples"] != expected):
        raise ValueError("collector work or requested samples differ from manifest")
    validate_position_checks(entry, raw)
    if returncode is not None and type(returncode) is not int:
        raise ValueError("returncode must be an integer or null")
    expected_checksum = _expected_checksum(raw["elements"])
    encoded_expected = raw.get("expected_checksum")
    if not isinstance(encoded_expected, str) or not re.fullmatch(r"0|[1-9][0-9]*", encoded_expected) or int(encoded_expected) != expected_checksum:
        raise ValueError("collector expected checksum differs from independently calculated checksum")
    source_samples = raw.get("samples")
    if not isinstance(source_samples, list) or len(source_samples) > expected:
        raise ValueError("invalid collector samples")
    samples = []
    for index, sample in enumerate(source_samples, start=1):
        if not isinstance(sample, dict) or type(sample.get("index")) is not int or sample["index"] != index:
            raise ValueError("collector samples must have consecutive indices")
        checksum = sample.get("checksum")
        flag = sample.get("checksum_matches")
        if (not isinstance(checksum, str) or not re.fullmatch(r"0|[1-9][0-9]*", checksum)
                or int(checksum) > (1 << 64) - 1 or type(flag) is not bool):
            raise ValueError("invalid collector checksum or flag")
        matches_expected = int(checksum) == expected_checksum
        if flag != matches_expected:
            raise ValueError("collector checksum flag contradicts observed checksum")
        samples.append({"index": index, "elapsed_seconds": sample.get("elapsed_seconds"),
                        "correctness_status": "pass" if matches_expected else "fail"})
    if raw_status == "complete" and (len(samples) != expected
                                      or any(s["correctness_status"] != "pass" for s in samples)):
        raise ValueError("complete collector output contradicts its sample records")
    complete = returncode == 0 and raw_status == "complete"
    trial = {"schema": "synapse-memory-trial/0.1", "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "raw_capture_sha256": hashlib.sha256(raw_bytes).hexdigest(), "configuration_id": configuration_id,
            "invocation_id": invocation_id, "operation": "streaming", "boundary": entry["boundary"],
            "read_bytes": read_bytes, "write_bytes": write_bytes, "expected_samples": expected,
            "provenance": provenance, "process_status": "complete" if complete else "partial",
            "collector_returncode_reported": returncode,
            "samples": samples, "scientific_acceptance": "unverified",
            "normalization_limit": "Manifest provenance and collector bytes are declarations, not proof of execution or placement."}
    if observed_affinity is not None:
        trial["affinity"] = observed_affinity
    if "position_checks" in raw:
        trial["position_checks"] = raw["position_checks"]
    return trial
