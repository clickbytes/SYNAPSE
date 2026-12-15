"""Audit a single Q-0015/Q-0023 copy trace and its embedded correctness result."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def review(path):
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute("""
            SELECT start, end, bytes, copyKind, globalPid, contextId, deviceId, streamId, correlationId
            FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
        """).fetchall()
        if len(records) != 3 or [r[3] for r in records] != [1, 8, 2]:
            raise ValueError("expected exactly H2D, D2D and D2H memory activity")
        upload, copy, download = records
        if len({r[4:7] for r in records}) != 1 or any(r[1] <= r[0] for r in records):
            raise ValueError("invalid intervals or mixed process/device/context")
        pid = copy[4]
        files = db.execute("""
            SELECT s.value FROM ANALYSIS_FILE f JOIN StringIds s ON s.id=f.contentId
            WHERE f.globalPid=? AND f.filename LIKE '%/streams/stdout_%'
        """, (pid,)).fetchall()
        if len(files) != 1:
            raise ValueError("missing unique target stdout")
        output = json.loads(files[0][0])
        calls = db.execute("""
            SELECT r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId WHERE r.correlationId=?
        """, (copy[-1],)).fetchall()
        if len(calls) != 1 or not calls[0][2].startswith("cudaMemcpyAsync"):
            raise ValueError("missing unique matching D2D runtime call")

    if (output["schema"] != "synapse-phase-copy-control/0.1" or output["trace_only"] is not True
            or output["mode"] != "copy" or output["device_ordinal"] != copy[6]
            or copy[2] != output["bytes"] or download[2] != copy[2] or upload[2] < copy[2]):
        raise ValueError("copy trace does not match the application output")
    fields = ("start_ns", "end_ns", "bytes", "copy_kind", "pid", "context", "device", "stream", "correlation")
    return {"trace_sha256": checksum, "application": output,
            "overlap_upload_copy_ns": max(0, min(upload[1], copy[1]) - max(upload[0], copy[0])),
            "upload": dict(zip(fields, upload)), "copy": dict(zip(fields, copy)), "download": dict(zip(fields, download)),
            "copy_runtime_call": dict(zip(("start_ns", "end_ns", "api"), calls[0]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.export), indent=2))
