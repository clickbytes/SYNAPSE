"""Check a proposed four-invocation CPU footprint pilot without running it."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.normalize_cpu_memory_capture import declared_cpu_affinity
from benchmarks.run_cpu_memory import validate_cpu_memory_manifest
from benchmarks.verify_captured_run import _decode_json


def plan_cpu_memory_pilot(manifest_path):
    raw = Path(manifest_path).read_bytes()
    manifest = _decode_json(raw, "memory manifest")
    _, _, entries = validate_cpu_memory_manifest(manifest)
    if any(entry["operation"] != "streaming" for entry in entries):
        raise ValueError("CPU memory pilot requires streaming configurations")
    if len(entries) != 4:
        raise ValueError("exactly four ordered configurations required")
    rows = []
    common = None
    for index, entry in enumerate(entries, 1):
        count, samples = entry["read_bytes"], entry["expected_samples"]
        boundary, policy = entry["boundary"], entry.get("position_checks", False)
        affinity = declared_cpu_affinity(entry)
        if affinity is None:
            raise ValueError("pilot affinity required")
        provenance = entry["provenance"]
        settings = (entry["operation"], boundary, samples, policy, affinity,
                    json.dumps({key: value for key, value in provenance.items() if key != "footprint"}, sort_keys=True))
        if common is not None and settings != common:
            raise ValueError("pilot settings must match across configurations")
        common = settings
        rows.append({"slot": index, "configuration_id": entry["configuration_id"],
                     "invocation_id": entry["invocation_id"], "read_bytes_per_sample": count,
                     "expected_samples": samples, "timed_read_bytes": count * samples})
    sizes = [row["read_bytes_per_sample"] for row in rows]
    if not (sizes[0] < sizes[1] and sizes[1] == sizes[2] and sizes[2] > sizes[3] and sizes[3] == sizes[0]):
        raise ValueError("footprints must be small, large, large, small")
    if (entries[0]["provenance"]["footprint"] != entries[3]["provenance"]["footprint"]
            or entries[1]["provenance"]["footprint"] != entries[2]["provenance"]["footprint"]):
        raise ValueError("matching footprint sizes require matching labels")
    if entries[0]["provenance"]["footprint"] == entries[1]["provenance"]["footprint"]:
        raise ValueError("distinct footprint sizes require distinct labels")
    return {"schema": "synapse-cpu-memory-pilot-plan/0.1", "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "planning_only": True, "actual_order": "unverified", "affinity": common[4],
            "position_checks_required": common[3], "boundary": common[1], "rows": rows,
            "aggregate_registered_timed_read_bytes": sum(row["timed_read_bytes"] for row in rows),
            "limitations": ["Registered row order does not establish launch order or execution.",
                            "Timed reads exclude initialization, diagnostic reads and runtime overhead.",
                            "This plan does not establish scientific acceptance, placement or cache residency."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="preregistered memory manifest")
    args = parser.parse_args(argv)
    try:
        report = plan_cpu_memory_pilot(args.manifest)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
