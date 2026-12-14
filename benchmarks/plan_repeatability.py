#!/usr/bin/env python3
"""Project a frozen single block into a non-executable repeatability plan."""

import argparse
from collections import Counter
import hashlib
import json
import sys
from pathlib import Path

from benchmarks.run_frozen_matrix import validate_manifest


def plan_repeatability(manifest, blocks):
    """Return a planning projection; do not treat it as a preregistration."""
    if not isinstance(blocks, int) or isinstance(blocks, bool) or blocks < 1:
        raise ValueError("blocks must be a positive integer")
    validate_manifest(manifest)
    if manifest["protocol"]["warmup"] != 0:
        raise ValueError("planning requires built-in warmup only")
    commands = manifest["commands"]
    if len(commands) % 2:
        raise ValueError("commands must form adjacent CPU/CUDA pairs")
    pairs = []
    seen_cells = set()
    for index in range(0, len(commands), 2):
        first, second = commands[index:index + 2]
        if (first["phase"] != "measurement" or second["phase"] != "measurement"
                or first["cell"] != second["cell"]
                or {first["backend"], second["backend"]} != {"cpu", "cuda"}):
            raise ValueError("commands must form adjacent CPU/CUDA measurement pairs for the same cell")
        if first["cell"] in seen_cells:
            raise ValueError("each cell must appear in exactly one pair")
        seen_cells.add(first["cell"])
        pairs.append((first["cell"], first, second))

    repetitions = manifest["protocol"]["repetitions"]
    projected_blocks = []
    for block_index in range(1, blocks + 1):
        reverse = block_index % 2 == 0
        ordered_pairs = reversed(pairs) if reverse else pairs
        projection = []
        for pair_index, (cell, first, second) in enumerate(ordered_pairs, start=1):
            ordered_commands = (second, first) if reverse else (first, second)
            pair_id = "block-%d-pair-%d" % (block_index, pair_index)
            projection.append({
                "pair_id": pair_id,
                "cell": cell,
                "invocations": [
                    {"invocation_id": "%s-invocation-%d" % (pair_id, i),
                     "backend": command["backend"], "source_command_id": command["id"]}
                    for i, command in enumerate(ordered_commands, start=1)
                ],
            })
        projected_blocks.append({
            "block_id": "block-%d" % block_index,
            "pairs": projection,
            "measurement_commands": len(commands),
            "requested_repetitions": len(commands) * repetitions,
        })
    return {
        "schema": "synapse-repeatability-plan/draft",
        "status": "planning-only",
        "preregistered": False,
        "blocks": projected_blocks,
        "measurement_commands_per_block": len(commands),
        "requested_repetitions_per_block": len(commands) * repetitions,
        "total_measurement_commands": blocks * len(commands),
        "total_requested_repetitions": blocks * len(commands) * repetitions,
    }


def reconcile_repeatability(plan, summaries):
    """Reconcile process records only; scientific acceptance remains unverified."""
    if not isinstance(plan, dict) or plan.get("schema") != "synapse-repeatability-plan/draft":
        raise ValueError("unsupported repeatability plan")
    if not isinstance(plan.get("blocks"), list) or not isinstance(summaries, dict):
        raise ValueError("plan blocks and summary mapping are required")
    expected_blocks = {}
    all_invocations = set()
    for block in plan["blocks"]:
        if not isinstance(block, dict) or not isinstance(block.get("block_id"), str) or not isinstance(block.get("pairs"), list):
            raise ValueError("invalid plan block")
        block_id = block["block_id"]
        if not block_id or block_id in expected_blocks:
            raise ValueError("duplicate or empty block ID")
        expected = {}
        for pair in block["pairs"]:
            if not isinstance(pair, dict) or not isinstance(pair.get("cell"), str) or not isinstance(pair.get("invocations"), list):
                raise ValueError("invalid plan pair")
            for invocation in pair["invocations"]:
                if not isinstance(invocation, dict):
                    raise ValueError("invalid planned invocation")
                invocation_id = invocation.get("invocation_id")
                if not isinstance(invocation_id, str) or not invocation_id or invocation_id in all_invocations:
                    raise ValueError("duplicate or empty planned invocation ID")
                if invocation.get("backend") not in ("cpu", "cuda"):
                    raise ValueError("invalid planned backend")
                all_invocations.add(invocation_id)
                expected[invocation_id] = (pair["cell"], invocation["backend"])
        if not expected:
            raise ValueError("block must contain planned invocations")
        expected_blocks[block_id] = expected
    if not expected_blocks or any(block_id not in expected_blocks for block_id in summaries):
        raise ValueError("unknown block ID or empty plan")

    results = []
    for block_id, expected in expected_blocks.items():
        if block_id not in summaries:
            results.append({"block_id": block_id, "status": "missing", "planned": len(expected), "recorded": 0})
            continue
        summary = summaries[block_id]
        if (not isinstance(summary, dict) or summary.get("schema") != "synapse-benchmark-run/0.2"
                or not isinstance(summary.get("commands"), list)):
            raise ValueError("supported run summary schema and commands array are required")
        seen = set()
        complete = True
        positions = {command_id: index for index, command_id in enumerate(expected)}
        previous_position = -1
        for command in summary["commands"]:
            if not isinstance(command, dict) or not isinstance(command.get("id"), str):
                raise ValueError("invalid summary command")
            command_id = command["id"]
            if command_id in seen or command_id not in expected:
                raise ValueError("duplicate or unknown command ID")
            if positions[command_id] <= previous_position:
                raise ValueError("command order differs from plan")
            previous_position = positions[command_id]
            seen.add(command_id)
            if (command.get("cell"), command.get("backend")) != expected[command_id] or command.get("phase") != "measurement":
                raise ValueError("command cell, backend or phase differs from plan")
            if (command.get("status") != "complete" or command.get("process_status") != "complete"
                    or type(command.get("returncode")) is not int or command["returncode"] != 0):
                complete = False
        all_commands_complete = complete and len(seen) == len(expected)
        if summary.get("status") == "complete" and not all_commands_complete:
            raise ValueError("complete summary contradicts its command records")
        status = "process-complete" if summary.get("status") == "complete" else "partial"
        results.append({"block_id": block_id, "status": status, "planned": len(expected), "recorded": len(seen),
                        "manifest_sha256_reported": summary.get("manifest_sha256")})
    overall = "process-complete" if all(item["status"] == "process-complete" for item in results) else (
        "missing" if all(item["status"] == "missing" for item in results) else "partial")
    hashes = [item["manifest_sha256_reported"] for item in results
              if isinstance(item.get("manifest_sha256_reported"), str) and item["manifest_sha256_reported"]]
    repeated_hashes = sorted(value for value, count in Counter(hashes).items() if count > 1)
    if repeated_hashes:
        overall = "partial"
    return {"status": overall, "scientific_acceptance": "unverified", "blocks": results,
            "repeated_reported_manifest_hashes": repeated_hashes,
            "limitations": ["Structural reconciliation only; verify_captured_run is required independently for each block.",
                            "Reported manifest hashes are not validated or bound to the source plan."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--blocks", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        raw_manifest = Path(args.manifest).read_bytes()
        manifest = json.loads(raw_manifest.decode("utf-8"))
        plan = plan_repeatability(manifest, args.blocks)
        plan["input_manifest_sha256"] = hashlib.sha256(raw_manifest).hexdigest()
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
