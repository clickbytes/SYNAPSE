"""Audit the two kernel events in a single Q-0015 Nsight Systems export."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def review(path, compute, memory, schedule):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        fields = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        required = {"start", "end", "deviceId", "contextId", "streamId", "globalPid", "shortName"}
        if not required <= fields:
            raise ValueError(f"missing kernel columns: {sorted(required - fields)}")
        rows = db.execute("""
            SELECT k.start, k.end, k.deviceId, k.contextId, k.streamId, k.globalPid, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k LEFT JOIN StringIds AS s ON s.id = k.shortName
            ORDER BY k.start, k.end
        """).fetchall()
    if len(rows) != 2 or {row[-1] for row in rows} != {compute, memory}:
        raise ValueError(f"expected exactly one kernel of each role, got {[row[-1] for row in rows]}")
    for start, end, device, context, stream, pid, _ in rows:
        if any(type(value) is not int for value in (start, end, device, context, stream, pid)) or end <= start:
            raise ValueError("invalid or incomplete kernel identity or device interval")
    first, second = rows
    if (first[2], first[3], first[5]) != (second[2], second[3], second[5]):
        raise ValueError("trace kernels are on different devices, contexts or processes")
    expected_first = compute if schedule.endswith("cm") else memory
    if schedule.startswith(("serial-", "dependency-")) and first[-1] != expected_first:
        raise ValueError("ordered control executed its kernels in the wrong order")
    if (first[4] == second[4]) != schedule.startswith("serial-"):
        raise ValueError("kernel stream topology does not match the requested schedule")
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    envelope = max(first[1], second[1]) - min(first[0], second[0])
    summed = sum(row[1] - row[0] for row in rows)
    return {
        "status": "eligible",
        "schedule": schedule,
        "envelope_ns": envelope,
        "summed_kernel_ns": summed,
        "overlap_ns": intersection,
        "gap_ns": envelope - (summed - intersection),
        "events": [dict(zip(("start_ns", "end_ns", "device", "context", "stream", "process", "kernel"), row)) for row in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("schedule", choices=[f"{mode}-{order}" for mode in ("serial", "dependency", "common") for order in ("cm", "mc")])
    parser.add_argument("--compute", required=True, help="exact trace short name")
    parser.add_argument("--memory", required=True, help="exact trace short name")
    args = parser.parse_args()
    try:
        report = review(args.export, args.compute, args.memory, args.schedule)
        report["sha256"] = hashlib.sha256(args.export.read_bytes()).hexdigest()
    except (OSError, sqlite3.Error, ValueError) as error:
        print(json.dumps({"status": "ineligible", "reason": str(error)}))
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
