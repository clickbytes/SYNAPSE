"""Reconcile a full phase-control JSONL block with one Nsight SQLite export."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from benchmarks.verify_captured_run import _decode_json

MODES = ("compute", "memory", "serial_cm", "serial_mc", "dependency_cm", "dependency_mc", "common_cm", "common_mc")
NAMES = {"compute": "phase_control_compute", "memory": "phase_control_memory"}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def review(sqlite_path, jsonl_path=None):
    sqlite_path = Path(sqlite_path).resolve(strict=True)
    jsonl_path = Path(jsonl_path).resolve(strict=True) if jsonl_path is not None else None
    # A closed export must be self-contained; a live WAL invalidates file hashing.
    if any(Path(str(sqlite_path) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("SQLite sidecar present; supply a closed self-contained export")
    trace_hash = hashlib.sha256(sqlite_path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(sqlite_path.as_uri() + "?mode=ro", uri=True)) as db:
        pids = db.execute("SELECT DISTINCT globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
        if len(pids) != 1 or type(pids[0][0]) is not int:
            raise ValueError("trace must contain exactly one kernel process")
        matched_pid = pids[0][0]
        embedded = db.execute("""SELECT a.filename, s.value FROM ANALYSIS_FILE a
                               LEFT JOIN StringIds s ON s.id=a.contentId
                               WHERE a.globalPid=? AND replace(a.filename, char(92), '/') LIKE '%/streams/stdout_%.log'""",
                              (matched_pid,)).fetchall()
    if len(embedded) != 1 or not isinstance(embedded[0][1], str):
        raise ValueError("trace lacks unique embedded stdout for kernel process")
    raw = embedded[0][1].encode("utf-8")
    external = jsonl_path.read_bytes() if jsonl_path is not None else None
    if external is not None and external.splitlines() != raw.splitlines():
        raise ValueError("supplied JSONL differs from embedded process stdout")
    lines = raw.splitlines()
    if len(lines) != 56 or any(not line.strip() for line in lines):
        raise ValueError("expected exactly 56 JSONL records")
    rows = [_decode_json(line, "phase-control JSONL record") for line in lines]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid JSONL record")
    block = rows[0].get("block")
    if type(block) is not int or block not in range(4):
        raise ValueError("invalid block")
    names = [MODES[((j + (4 if block >= 2 else 0)) % 8) if block % 2 == 0
                   else 7 - ((j + (4 if block >= 2 else 0)) % 8)] for j in range(8)]
    identity = None
    launches = []
    for i, row in enumerate(rows):
        mode = names[i % 8]
        checks = {"schema": "synapse-phase-control/0.1", "mode": mode, "block": block,
                  "order_index": i % 8 + 1, "iteration": i // 8 + 1, "warmup": i // 8 < 2,
                  "trace_only": False, "device_ordinal": 0, "compute_blocks": 24, "compute_threads": 128,
                  "rounds": 200000, "memory_blocks": 96, "memory_threads": 256, "memory_words": 16777216,
                  "correct": True}
        if any(type(row.get(key)) is not type(value) or row.get(key) != value for key, value in checks.items()):
            raise ValueError(f"record {i + 1}: metadata or correctness mismatch")
        current_identity = tuple(row.get(key) for key in ("pci", "sm", "runtime_version", "driver_version"))
        if (not all(isinstance(v, str) and v for v in current_identity[:2]) or
                any(type(v) is not int or v <= 0 for v in current_identity[2:])):
            raise ValueError(f"record {i + 1}: invalid device identity")
        if identity is not None and current_identity != identity:
            raise ValueError("device identity differs across block")
        identity = current_identity
        roles = [mode] if mode in ("compute", "memory") else (
            ["compute", "memory"] if mode.endswith("_cm") else ["memory", "compute"])
        for role in ("compute", "memory"):
            duration, checksum = row.get(role + "_completion_ms"), row.get(role + "_checksum")
            if role in roles:
                if not positive(duration) or not isinstance(checksum, str) or not checksum.isascii() or not checksum.isdigit():
                    raise ValueError(f"record {i + 1}: invalid {role} result")
            elif duration is not None or checksum is not None:
                raise ValueError(f"record {i + 1}: unexpected {role} result")
        if not positive(row.get("device_envelope_ms")) or type(row.get("host_ns")) is not int or row["host_ns"] < 0:
            raise ValueError(f"record {i + 1}: invalid timing")
        launches.extend((i, role) for role in roles)

    with closing(sqlite3.connect(sqlite_path.as_uri() + "?mode=ro", uri=True)) as db:
        kernels = db.execute("""SELECT k.start,k.end,k.deviceId,k.contextId,k.streamId,k.globalPid,
                                     k.correlationId,s.value
                              FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id=k.shortName""").fetchall()
        runtime = db.execute("""SELECT r.start,r.end,r.globalTid,r.correlationId,s.value
                              FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON s.id=r.nameId""").fetchall()
    if len(kernels) != 98 or len(launches) != 98:
        raise ValueError("expected exactly 98 kernel events")
    matched = []
    for kernel in kernels:
        start, end, device, context, stream, pid, correlation, name = kernel
        if (any(type(v) is not int for v in (start, end, device, context, stream, pid, correlation))
                or start < 0 or end <= start or device != 0 or name not in NAMES.values()):
            raise ValueError("invalid or unexpected kernel event")
        calls = [r for r in runtime if type(r[2]) is int and (r[2] & ~0xffffff) == pid
                 and r[3] == correlation and isinstance(r[4], str) and r[4].startswith("cudaLaunchKernel")]
        if len(calls) != 1 or type(calls[0][0]) is not int or type(calls[0][1]) is not int or calls[0][1] < calls[0][0]:
            raise ValueError("kernel launch correlation missing or ambiguous")
        matched.append((calls[0][0], calls[0][1], kernel))
    if len({(v[2][5], v[2][6]) for v in matched}) != 98:
        raise ValueError("duplicate kernel correlation")
    matched.sort(key=lambda v: v[0])
    if any(a[0] == b[0] for a, b in zip(matched, matched[1:])):
        raise ValueError("ambiguous runtime launch order")
    if len({(x[2][2], x[2][3], x[2][5]) for x in matched}) != 1:
        raise ValueError("multiple devices, contexts or processes")
    trials = [{"mode": row["mode"], "iteration": row["iteration"], "warmup": row["warmup"], "kernels": {}}
              for row in rows]
    for (trial_index, role), (_, _, kernel) in zip(launches, matched):
        start, end, _, _, stream, _, correlation, name = kernel
        if name != NAMES[role]:
            raise ValueError(f"record {trial_index + 1}: kernel launch order mismatch")
        trials[trial_index]["kernels"][role] = {"start_ns": start, "end_ns": end,
                                                   "stream_id": stream, "correlation_id": correlation}
    stream_roles = {role: set() for role in NAMES}
    for index, trial in enumerate(trials):
        mode, events = trial["mode"], trial["kernels"]
        for role, event in events.items():
            if not (mode.startswith("serial_") and role == "memory"):
                stream_roles[role].add(event["stream_id"])
        if len(events) == 2:
            c, m = events["compute"], events["memory"]
            if (c["stream_id"] == m["stream_id"]) != mode.startswith("serial_"):
                raise ValueError(f"record {index + 1}: stream topology mismatch")
            if mode.startswith(("serial_", "dependency_")):
                first, second = (c, m) if mode.endswith("_cm") else (m, c)
                if first["end_ns"] > second["start_ns"]:
                    raise ValueError(f"record {index + 1}: dependency ordering mismatch")
            overlap = max(0, min(c["end_ns"], m["end_ns"]) - max(c["start_ns"], m["start_ns"]))
            trial["overlap_ns"] = overlap
        else:
            trial["overlap_ns"] = None
    if any(len(stream_roles[role]) != 1 for role in NAMES) or stream_roles["compute"] == stream_roles["memory"]:
        raise ValueError("worker stream identities vary or coincide")
    if (hashlib.sha256(sqlite_path.read_bytes()).hexdigest() != trace_hash
            or (jsonl_path is not None and jsonl_path.read_bytes() != external)):
        raise ValueError("input changed during review")
    device, context, pid = next(iter({(x[2][2], x[2][3], x[2][5]) for x in matched}))
    return {"schema": "synapse-phase-control-block-trace-review/0.1", "status": "complete",
            "trace_sha256": trace_hash, "stdout_sha256": hashlib.sha256(raw).hexdigest(), "block": block,
            "device_ordinal": device, "context_id": context, "global_pid": pid, "declared_pci": identity[0],
            "stdout_binding": "embedded stdout matched to kernel globalPid" if external is None else
                              "embedded stdout matched to kernel globalPid; supplied JSONL matches by lines",
            "external_stdout_sha256": hashlib.sha256(external).hexdigest() if external is not None else None,
            "trials": trials, "limitations": ["Process and stdout association is declared by the Nsight export.",
            "Recorded kernel overlap does not establish hardware resource use or scientific acceptance."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("jsonl", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(review(args.sqlite, args.jsonl), indent=2, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError) as error:
        print(json.dumps({"status": "ineligible", "reason": str(error)}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
