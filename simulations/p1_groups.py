"""Matched request-level replay. A group shares reads, never MAC work."""

from collections import Counter
import json
from simulations.p1_timing import Hardware, ceil, simulate, matrix_cycles, tiles
from simulations.p1_reuse import ARCHIVE, compare, read
from simulations.packed import OPS


def load():
    serial = read(ARCHIVE / "stream.txt")
    folder = ARCHIVE.parent / "reuse"
    report = compare(serial, read(folder / "stream.txt"))
    expected = json.loads((folder / "summary.json").read_text())
    expected.pop("trace_sha256")
    if report != expected:
        raise ValueError("receipt mismatch")
    stream = [
        (p, i, OPS[op], d, a, b, w, n, k) for p, _, i, op, d, a, b, _, w, n, k in serial
    ]
    events = []
    baseline = simulate(stream, Hardware(), events)
    if baseline != json.loads((ARCHIVE / "timing.json").read_text())["double"]:
        raise ValueError("P1 baseline drift")
    return stream, events, report


def replay(inputs, grouped, resident, h=Hardware(), explicit=False):
    stream, events, report = inputs
    if h != Hardware():
        raise ValueError("frozen event costs require default hardware")
    lanes = 3 if grouped else 1
    s = report["storage"]
    history = sum(k for _, _, op, *_, k in stream if op == "KV_WRITE")
    allocation = dict(
        s,
        vectors=s["vectors"] // 3 * lanes,
        latches=s["decoded"] * lanes,
        packed=s["packed"] * h.rows * (h.buffers + 1),
        history=history if resident else 0,
    )
    if sum(allocation.values()) > h.capacity:
        raise ValueError("capacity")
    prompt = Counter()
    feedback = Counter()
    regs = {}
    for row, event in zip(stream, events, strict=True):
        pos, pc, op, d, a, b, w, n, kv = row
        p, i, name, start, end, payload, cache, local = event
        if (pos, pc, op, w, kv) != (p, i, name, payload, cache):
            raise ValueError("event mismatch")
        r = prompt if pos < 3 else feedback
        cycles = end - start
        if op == "MATVEC":
            width = regs[a]
            r["macs"] += width * n
            batch = lanes if pos < 3 else 1
            if pos == 0 or batch == 1:
                stride = w // n
                if explicit:
                    for *_, duration in tiles(n, width, stride, h, lanes=batch):
                        pass
                else:
                    duration = matrix_cycles(n, width, stride, h, lanes=batch)
                cycles = batch * (1 + ceil(width * 4, h.local)) + duration
                local = 2 * w + 4 * batch * (width + n)
                r["tiles"] += ceil(n, h.rows)
            else:
                cycles = local = w = 0
        elif op == "KV_WRITE":
            if resident:
                local = 2 * kv
                cycles = 1 + ceil(local, h.local)
            else:
                r["kv_write"] += kv
        elif op == "ATTENTION":
            r["macs"] += 2 * n * (pos + 1)
            if resident:
                cycles -= h.latency + ceil(kv, min(h.local, h.bus))
                local -= kv
            else:
                r["kv_read"] += kv
        if n:
            regs[d] = n
        r["weights"] += w
        r["cycles"] += cycles
        r["local_bytes"] += local
    for phase in (prompt, feedback):
        phase["external"] = phase["weights"] + phase["kv_read"] + phase["kv_write"]
    if [prompt["weights"], feedback["weights"]] != report[
        "grouped" if grouped else "serial"
    ]:
        raise ValueError("weight mismatch")
    return dict(
        grouped=grouped,
        resident=resident,
        allocation=allocation,
        prompt=dict(prompt),
        feedback=dict(feedback),
    )


def run(explicit=False):
    inputs = load()
    results = [
        replay(inputs, g, k, explicit=explicit)
        for k in (False, True)
        for g in (False, True)
    ]
    for serial, group in (results[:2], results[2:]):
        if (
            serial["feedback"] != group["feedback"]
            or serial["prompt"]["macs"] != group["prompt"]["macs"]
        ):
            raise ValueError("dependency or work mismatch")
    baseline = json.loads((ARCHIVE / "timing.json").read_text())["double"]["tokens"]
    for phase, rows in [("prompt", baseline[:3]), ("feedback", baseline[3:])]:
        if any(results[0][phase][k] != sum(r[k] for r in rows) for k in rows[0]):
            raise ValueError("serial accounting mismatch")
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
