"""Registered lockstep decode check, with two private sequence histories."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from gguf import GGUFReader
from simulations.packed import execute, sha, SHA, WIDTHS
from simulations.p1_groups import load, Hardware, ceil, tiles
from simulations.p1_reuse import ARCHIVE, read


def collect(folder, model):
    if sha(model) != SHA:
        raise ValueError("model hash")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    for prompt in [[1000], [1001], [1000, 1001]]:
        count = len(prompt)
        dest = folder / ("private-pair" if count == 2 else f"private-{prompt[0]}")
        dest.mkdir(parents=True)
        execute(
            model,
            tensors,
            prompt + [-1] * count,
            36,
            dest,
            dest / "stream.txt",
            group=count,
            contexts=count,
        )


def service():
    stream, events, report = load()
    h = Hardware()
    s = report["storage"]
    capacity = (
        (s["vectors"] // 3 + s["decoded"]) * 2
        + s["packed"] * h.rows * 3
        + s["decoded"]
        + s["gain"]
        + s["kv"]
        + s["scores"]
    )
    if capacity > h.capacity:
        raise ValueError("capacity")
    single = pair = 0
    regs = {}
    for row, event in zip(stream, events, strict=True):
        pos, pc, op, d, a, b, w, n, kv = row
        if pos > 1:
            break
        if pos == 1:
            cost = event[4] - event[3]
            single += cost
            if op == "MATVEC":
                width = regs[a]
                for *_, duration in tiles(n, width, w // n, h, lanes=2):
                    pass
                pair += 2 * (1 + ceil(4 * width, h.local)) + duration
            else:
                pair += 2 * cost
        if n:
            regs[d] = n
    return dict(
        local_capacity_used=capacity,
        serial_cycles_per_request=single,
        lockstep_cycles_per_pair=pair,
    )


def audit(folder):
    def get(label, count):
        path = folder / f"private-{label}"
        trace = np.fromfile(path / "trace.f32", dtype="<f4").reshape(
            2, count, sum(WIDTHS.values()) + 151936
        )
        if not np.isfinite(trace).all():
            raise ValueError("nonfinite trace")
        return trace, read(path / "stream.txt")

    pair, log = get("pair", 2)
    template = read(ARCHIVE / "stream.txt")[:1394]
    expected = []
    receipts = []
    for lane, token in enumerate([1000, 1001]):
        isolated, stream = get(token, 1)
        if pair[:, lane].tobytes() != isolated[:, 0].tobytes():
            raise ValueError("output mismatch")
        top = isolated[:, 0, -151936:].argmax(1).tolist()
        for row, ref in zip(stream, template, strict=True):
            pos = row[0]
            if row != [ref[0], (token, top[0])[ref[0]], *ref[2:]]:
                raise ValueError("private stream mismatch")
            target = row.copy()
            target[0] = pos * 2 + lane
            if lane and target[3] == 2:
                target[8] = 0
            expected.append(target)
        receipts.append(
            dict(token=token, top=top, sha256=sha256(isolated.tobytes()).hexdigest())
        )
    expected.sort(key=lambda r: (r[0] // 2, r[2], r[0]))
    if expected != log:
        raise ValueError("lockstep routing mismatch")
    old = 2 * sum(r[8] for r in template if r[0] == 1)
    new = sum(r[8] for r in log if r[0] >= 2)
    if new * 100 > old * 55:
        raise ValueError("payload target")
    return dict(
        model=SHA,
        requests=receipts,
        serial_feedback_bytes=old,
        lockstep_feedback_bytes=new,
        **service(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.folder, Path("dist/q.gguf"))
    print(json.dumps(audit(args.folder), indent=2))
