"""Review a registered four-slot CPU pilot and optional local order journal."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from benchmarks.plan_cpu_memory_pilot import plan_cpu_memory_pilot
from benchmarks.review_cpu_memory_run import review_runs
from benchmarks.verify_captured_run import _decode_json


def review_cpu_memory_pilot(manifest_path, directories, journal_path=None):
    plan = plan_cpu_memory_pilot(manifest_path)
    if not isinstance(directories, (list, tuple)):
        raise ValueError("directories must be a list")
    captures = review_runs(directories)["runs"] if directories else []
    slots = [dict(row, captures=[], status="missing", journal_status="unrecorded") for row in plan["rows"]]
    unmatched = []
    for capture in captures:
        matches = [slot for slot in slots if capture.get("manifest_sha256") == plan["manifest_sha256"]
                   and capture.get("configuration_id") == slot["configuration_id"]
                   and capture.get("invocation_id") == slot["invocation_id"]]
        if len(matches) == 1:
            matches[0]["captures"].append(capture)
        else:
            unmatched.append(capture)
    stdout_slots = defaultdict(list)
    for slot in slots:
        found = slot["captures"]
        if len(found) > 1:
            slot["status"] = "multiple"
        elif found:
            slot["status"] = found[0]["classification"]
            if slot["status"] == "complete" and "stdout_sha256" in found[0]:
                stdout_slots[found[0]["stdout_sha256"]].append(slot["slot"])

    order, order_reason = "unverified", "no journal supplied"
    journal_sha256, project_git_commit = None, None
    if journal_path is not None:
        journal_raw = Path(journal_path).read_bytes()
        journal_sha256 = hashlib.sha256(journal_raw).hexdigest()
        journal = _decode_json(journal_raw, "pilot journal")
        if (not isinstance(journal, dict) or set(journal) != {"schema", "manifest_sha256", "project_git_commit", "events"}
                or journal["schema"] != "synapse-cpu-memory-pilot-journal/0.1"
                or not isinstance(journal["manifest_sha256"], str) or not isinstance(journal["events"], list)
                or not isinstance(journal["project_git_commit"], str)
                or not re.fullmatch(r"[0-9a-f]{40}", journal["project_git_commit"])):
            raise ValueError("invalid pilot journal schema")
        project_git_commit = journal["project_git_commit"]
        events = journal["events"]
        previous = -1
        for event in events:
            if not isinstance(event, dict) or event.get("event") not in ("start", "finish"):
                raise ValueError("invalid journal event")
            keys = {"slot", "event", "elapsed_ns"}
            if event["event"] == "finish":
                keys |= {"run_id", "outcome", "receipt_sha256"}
                if event.get("outcome") == "failed":
                    keys.add("reason")
            if (set(event) != keys or type(event["slot"]) is not int or not 1 <= event["slot"] <= 4
                    or type(event["elapsed_ns"]) is not int or event["elapsed_ns"] < 0):
                raise ValueError("invalid journal event fields")
            if event["event"] == "finish":
                run_id, outcome, receipt = event["run_id"], event["outcome"], event["receipt_sha256"]
                if (outcome not in ("returned", "failed")
                        or (outcome == "failed" and (run_id is not None or receipt is not None
                            or not isinstance(event["reason"], str) or not event["reason"].strip()))
                        or (outcome == "returned" and (not isinstance(run_id, str) or not run_id.strip()
                            or not isinstance(receipt, str) or len(receipt) != 64
                            or any(c not in "0123456789abcdef" for c in receipt)))):
                    raise ValueError("invalid journal finish")
        order = "journal_mismatch"
        if journal["manifest_sha256"] != plan["manifest_sha256"]:
            order_reason = "journal manifest digest differs"
        elif len(events) > 8:
            order_reason = "journal has extra events"
        else:
            order_reason = None
            for i, event in enumerate(events):
                if (event["slot"] != i // 2 + 1 or event["event"] != ("start" if i % 2 == 0 else "finish")
                        or event["elapsed_ns"] <= previous):
                    order_reason = "journal sequence or elapsed times are inconsistent"
                    break
                previous = event["elapsed_ns"]
            if order_reason is None:
                for event in events:
                    slot = slots[event["slot"] - 1]
                    if event["event"] == "start":
                        slot["journal_status"] = "started"
                        continue
                    found = slot["captures"]
                    if event["outcome"] == "failed":
                        slot["journal_status"] = "failed"
                        slot["journal_failure_reason"] = event["reason"]
                        if found:
                            order_reason = "failed finish has an unreferenced capture"
                    elif (len(found) != 1 or found[0]["classification"] == "invalid"
                          or found[0].get("run_id") != event["run_id"]
                          or found[0].get("project_git_commit") != journal["project_git_commit"]
                          or found[0].get("receipt_sha256") != event["receipt_sha256"]):
                        order_reason = "journal finish does not match a retained capture"
                    else:
                        slot["journal_status"] = "returned"
                    if order_reason is not None:
                        break
                    if slot["journal_status"] == "failed" or slot["status"] != "complete":
                        if event is not events[-1]:
                            order_reason = "journal continued after a failed or partial slot"
                        break
            if order_reason is None:
                if len(events) < 8:
                    order, order_reason = "journal_incomplete", "journal covers only a prefix of the registered slots"
                else:
                    order, order_reason = "journal_consistent", "declared journal order matches retained captures"
    eligible = order == "journal_consistent" and not unmatched and all(s["status"] == "complete" for s in slots)
    return {"schema": "synapse-cpu-memory-pilot-review/0.1", "manifest_sha256": plan["manifest_sha256"],
            "scientific_acceptance": "unverified", "paired_comparison_eligible": eligible,
            "journal_sha256": journal_sha256, "project_git_commit": project_git_commit,
            "order_status": order, "order_reason": order_reason, "slots": slots, "unmatched_captures": unmatched,
            "identical_stdout": [{"sha256": digest, "slots": group} for digest, group in stdout_slots.items()
                                 if len(group) > 1],
            "limitations": ["A local journal is a declaration, not proof of actual execution or placement.",
                            "Review reconciles declared collector and Git identities. It does not verify the executable, loaded modules, Git tree, or preregistration chronology.",
                            "Identical stdout warrants provenance review and can occur in distinct executions.",
                            "Only supplied artifacts are reviewed; omitted attempts cannot be ruled out.",
                            "Eligibility does not establish scientific acceptance or cache residency."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("directories", nargs="*")
    parser.add_argument("--journal")
    args = parser.parse_args(argv)
    try:
        report = review_cpu_memory_pilot(args.manifest, args.directories, args.journal)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
