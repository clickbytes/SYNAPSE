"""Audit packed payload counters on the registered P1 three-position prompt."""

import argparse
import json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict

ARCHIVE = Path("experiments/phase2/p1")


def read(path):
    return [list(map(int, row.split())) for row in path.read_text().splitlines()]


def compare(serial, group):
    if len(serial) != 4 * 697 or len(serial) != len(group):
        raise ValueError("coverage")
    slots = defaultdict(int)
    sizes = {}
    row = decoded = gain = kv = 0
    expected = []
    for i, r in enumerate(serial):
        pos, token, pc, op, d, a, b, key, w, n, k = r
        if (pos, pc) != divmod(i, 697):
            raise ValueError("serial order")
        if op == 2:
            row = max(row, w // n)
            decoded = max(decoded, sizes[a])
        if op == 3:
            gain = max(gain, w)
        kv = max(kv, k)
        if n:
            sizes[d] = 4 * n
            slots[d] = max(slots[d], 4 * n)
        target = r.copy()
        if op == 2 and pos in (1, 2):
            target[8] = 0
        expected.append(target)
    expected.sort(key=lambda r: (r[0] >= 3, r[2], r[0]))
    if expected != group:
        raise ValueError("instruction, causal or byte mismatch")
    storage = dict(
        vectors=3 * sum(slots.values()),
        packed=row,
        decoded=decoded,
        gain=gain,
        kv=kv,
        scores=4 * 8,
    )
    if sum(storage.values()) > 4 * 1024**2:
        raise ValueError("overflow")

    def traffic(rows):
        return [
            sum(r[8] for r in rows if (r[0] == 3) == feedback)
            for feedback in (False, True)
        ]

    old, new = map(traffic, (serial, group))
    if new[1] != old[1] or 5 * new[0] >= 2 * old[0]:
        raise ValueError("traffic gate")
    return dict(serial=old, grouped=new, storage=storage)


def audit(folder, serial_trace):
    ref = json.loads((ARCHIVE / "check.json").read_text())
    check = json.loads((folder / "check.json").read_text())
    info = json.loads((folder / "execution.json").read_text())
    digest = sha256(serial_trace.read_bytes()).hexdigest()
    if info != dict(group=3, prompt=3, trace_sha256=digest) or check != ref:
        raise ValueError("output gate")
    return dict(
        trace_sha256=digest,
        **compare(read(ARCHIVE / "stream.txt"), read(folder / "stream.txt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("serial_trace", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.folder, args.serial_trace), indent=2))
