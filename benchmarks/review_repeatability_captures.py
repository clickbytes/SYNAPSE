#!/usr/bin/env python3
"""Review complete captured blocks and describe process medians offline."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from benchmarks.analyze_llama_bench_json import summarize_rows
from benchmarks.plan_repeatability import plan_repeatability, reconcile_repeatability
from benchmarks.summarize_repeatability import summarize_repeatability
from benchmarks.verify_captured_run import _decode_json, _direct_file, verify_run


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def review_captures(base_manifest_path, blocks, capture_dirs, *, minimum_complete_blocks):
    """Review captures conservatively; excluded blocks contribute no medians."""
    base_raw = Path(base_manifest_path).read_bytes()
    base = _decode_json(base_raw, "base manifest")
    plan = plan_repeatability(base, blocks)
    if not isinstance(capture_dirs, dict):
        raise ValueError("capture_dirs must map block IDs to directories")
    known = {block["block_id"] for block in plan["blocks"]}
    if any(key not in known for key in capture_dirs):
        raise ValueError("unknown block ID")
    source_commands = {command["id"]: command for command in base["commands"]}
    medians = {}
    reports = []
    for block in plan["blocks"]:
        block_id = block["block_id"]
        item = {"block_id": block_id, "status": "excluded", "reason": None,
                "manifest_sha256": None, "run_sha256": None, "host_inventory_sha256": None,
                "streams": []}
        reports.append(item)
        if block_id not in capture_dirs:
            item["reason"] = "capture directory missing"
            continue
        try:
            root = Path(capture_dirs[block_id]).resolve(strict=True)
            manifest_path = _direct_file(root, "manifest.json")
            run_path = _direct_file(root, "run.json")
            inventory_path = _direct_file(root, "host-inventory.json")
            manifest_raw, run_raw = manifest_path.read_bytes(), run_path.read_bytes()
            inventory_raw = inventory_path.read_bytes()
            pinned = {manifest_path: manifest_raw, run_path: run_raw, inventory_path: inventory_raw}
            item["manifest_sha256"], item["run_sha256"] = _digest(manifest_raw), _digest(run_raw)
            item["host_inventory_sha256"] = _digest(inventory_raw)
            manifest = _decode_json(manifest_raw, "block manifest")
            run = _decode_json(run_raw, "block run")
            if not isinstance(manifest, dict):
                raise ValueError("block manifest must be an object")
            if {k: v for k, v in manifest.items() if k != "commands"} != {k: v for k, v in base.items() if k != "commands"}:
                raise ValueError("block manifest fields differ from base, including budget")
            expected_invocations = [inv for pair in block["pairs"] for inv in pair["invocations"]]
            commands = manifest.get("commands")
            if not isinstance(commands, list) or len(commands) != len(expected_invocations):
                raise ValueError("block manifest command count differs from plan")
            for command, invocation in zip(commands, expected_invocations):
                if not isinstance(command, dict) or command.get("id") != invocation["invocation_id"]:
                    raise ValueError("block manifest command order or ID differs from plan")
                source = source_commands[invocation["source_command_id"]]
                if {k: v for k, v in command.items() if k != "id"} != {k: v for k, v in source.items() if k != "id"}:
                    raise ValueError("block command differs from source command")
            reconciliation = reconcile_repeatability(plan, {block_id: run})
            block_result = next(entry for entry in reconciliation["blocks"] if entry["block_id"] == block_id)
            if block_result["status"] != "process-complete":
                raise ValueError("block is not process-complete")
            verification = verify_run(root)
            if not verification.get("checks_passed"):
                raise ValueError("capture verification did not pass")
            if any(path.read_bytes() != raw for path, raw in pinned.items()):
                raise ValueError("manifest, run or inventory changed during verification")
            block_medians = {}
            for record in run["commands"]:
                metadata = record["stdout"]
                path = _direct_file(root, metadata["path"])
                raw = path.read_bytes()
                if len(raw) != metadata["bytes"] or _digest(raw) != metadata["sha256"]:
                    raise ValueError("stdout changed after verification")
                rows = _decode_json(raw, "measurement stdout")
                if not isinstance(rows, list) or len(rows) != 1:
                    raise ValueError("measurement must contain exactly one row")
                result = summarize_rows(rows, manifest["protocol"]["repetitions"],
                                        registered_revision=manifest["reference"]["llama_cpp_revision"])[0]
                if result["quality_checks"]["warnings"]:
                    raise ValueError("measurement analysis has quality warnings")
                block_medians[record["id"]] = result["throughput_tokens_per_second"]["sample_median"]
                item["streams"].append({"invocation_id": record["id"], "stdout_sha256": _digest(raw)})
            if any(path.read_bytes() != raw for path, raw in pinned.items()):
                raise ValueError("manifest, run or inventory changed during analysis")
            medians.update(block_medians)
            item["status"] = "included"
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            item["reason"] = str(exc)
            item["streams"] = []
    summary = summarize_repeatability(plan, medians, minimum_complete_blocks=minimum_complete_blocks)
    return {"schema": "synapse-repeatability-capture-review/draft", "scientific_acceptance": "unverified",
            "base_manifest_sha256": _digest(base_raw), "blocks": reports, "summary": summary,
            "limitations": ["Complete blocks only; incomplete or inconsistent captures are excluded.",
                            "Capture checks do not prove registered provenance, placement or numerical quality.",
                            "Budget and all non-command manifest fields must match the base exactly."]}


def main(argv=None):
    """Exit 0 when a report is produced, including partial reports; input errors exit 2."""
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit 0 means a report was produced, not that captures or scientific evidence were accepted; input errors exit 2.")
    parser.add_argument("base_manifest")
    parser.add_argument("--blocks", required=True, type=int)
    parser.add_argument("--minimum-complete-blocks", required=True, type=int)
    parser.add_argument("--capture", nargs=2, action="append", default=[], metavar=("BLOCK_ID", "DIRECTORY"))
    args = parser.parse_args(argv)
    capture_dirs = {}
    for block_id, directory in args.capture:
        if block_id in capture_dirs:
            parser.error("duplicate capture block ID: %s" % block_id)
        capture_dirs[block_id] = directory
    try:
        report = review_captures(args.base_manifest, args.blocks, capture_dirs,
                                 minimum_complete_blocks=args.minimum_complete_blocks)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
