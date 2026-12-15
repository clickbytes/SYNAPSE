"""Replay a checked P1 stream. Serial issue, overlap only inside MATVEC."""

import argparse
import gzip
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from gguf import GGUFReader
from benchmarks.paired import SHA, sha
from simulations.packed import OPS, compile_program


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Hardware:
    buffers: int = 2
    capacity: int = 4194304
    rows: int = 16
    bus: int = 32
    latency: int = 12
    local: int = 128
    decode: int = 128
    mac: int = 128

    def __post_init__(self):
        if self.buffers not in (1, 2) or any(
            type(x) is not int or x < 1 for x in asdict(self).values()
        ):
            raise ValueError("invalid hardware")


@dataclass(frozen=True)
class BankPolicy:
    shared: bool
    early: bool


def tiles(n, width, stride, h, policy=None, *, lanes=1):
    """Blocking DMA into each slot. Default ownership lasts through writeback."""
    if type(lanes) is not int or lanes < 1:
        raise ValueError("invalid group")
    free = [0] * h.buffers
    bus = alu = read_end = 0
    for i, start in enumerate(range(0, n, h.rows)):
        size = min(n - start, h.rows)
        payload = size * stride
        slot = i % h.buffers
        begin = max(bus, free[slot])
        if policy and policy.shared:
            begin = max(begin, read_end)
        bus = begin + h.latency + ceil(payload, min(h.bus, h.local))
        compute = max(bus, alu)
        # Three serial stages, one packed buffer bank and a vector bank.
        read_end = compute + ceil(payload, h.local)
        alu = (
            read_end
            + ceil(size * width, h.decode)
            + ceil(size * width * lanes, h.mac)
            + ceil(size * 4 * lanes, h.local)
        )
        free[slot] = read_end if policy and policy.early else alu
        yield slot, begin, bus, compute, alu


def matrix_cycles(n, width, stride, h, policy=None, *, lanes=1):
    """Exact initiation interval for uniform tiles. Replay ragged final tiles."""
    count, tail = divmod(n, h.rows)
    if tail:
        for *_, end in tiles(n, width, stride, h, policy, lanes=lanes):
            pass
        return end
    _, _, dma, _, first = next(tiles(n, width, stride, h, policy, lanes=lanes))
    service = first - dma
    if h.buffers == 1 and not (policy and policy.early):
        period = first
    elif h.buffers == 1 or (policy and policy.shared):
        period = max(service, ceil(stride * h.rows, h.local) + dma)
    else:
        period = max(service, dma)
    return first + (count - 1) * period


def validate(data, tensors, tokens):
    _, program = compile_program(tensors, 36)
    table = list(tensors.values())
    lines = data.splitlines()
    if len(lines) != len(tokens) * len(program) or not tokens:
        raise ValueError("incomplete stream")
    for index, line in enumerate(lines):
        pos, token, pc, opcode, d, a, b, key, weight, out, kv = map(int, line.split())
        p, i = divmod(index, len(program))
        op, *args = program[i]
        if (pos, token, pc, opcode, d, a, b, key) != (
            p,
            tokens[p],
            i,
            OPS.index(op),
            *args,
        ):
            raise ValueError("instruction mismatch")
        if not i:
            regs = {}
        expected = 0
        count = 0
        if op in ("EMBED", "NORM", "MATVEC"):
            t = table[key]
            expected = int(t.n_bytes)
            if op == "EMBED":
                expected //= int(t.shape[1])
                count = int(t.shape[0])
            elif op == "MATVEC":
                if regs[a] != int(t.shape[0]):
                    raise ValueError("shape")
                count = int(t.shape[1])
            else:
                count = regs[a]
        elif op in ("ADD", "MUL", "SILU", "ATTENTION", "ROPE"):
            count = regs[a]
        cache = 8192 * (1 if op == "KV_WRITE" else pos + 1 if op == "ATTENTION" else 0)
        if (weight, out, kv) != (expected, count, cache):
            raise ValueError(f"payload mismatch at {index}")
        if out:
            regs[d] = out
        yield pos, pc, op, d, a, b, weight, out, kv


def simulate(stream, h, events=None, *, policy=None, explicit=False):
    slots = {}
    peak = 0
    for _, _, op, d, a, b, w, n, kv in stream:
        slots[d] = max(slots.get(d, 0), 4 * n)
        peak = max(peak, min(n, h.rows) * (w // n) if op == "MATVEC" else w)
    # Reserve one full input latch for broadcast across all tiles, and
    # one staging slot for a complete query's KV history.
    latch = max(slots.values()) if slots else 0
    staging = max(row[-1] for row in stream)
    allocated = sum(slots.values()) + peak * h.buffers + latch + staging
    if policy is not None:
        allocated += peak  # packed compute latch in the ablation
    if allocated > h.capacity:
        raise ValueError("SRAM overflow")
    results = []
    for pos, pc, op, d, a, b, w, n, kv in stream:
        if pc == 0:
            regs = {}
            r = dict(
                cycles=0,
                weights=0,
                kv_read=0,
                kv_write=0,
                local_bytes=0,
                tiles=0,
                macs=0,
            )
            results.append(r)
        start = r["cycles"]
        cycles = 1
        local = 0
        r["weights"] += w
        if op == "MATVEC":
            width = regs[a]
            cycles += ceil(4 * width, h.local)
            local = 4 * (width + n) + 2 * w
            r["macs"] += width * n
            r["tiles"] += ceil(n, h.rows)
            if explicit:
                for *_, done in tiles(n, width, w // n, h, policy):
                    pass
            else:
                done = matrix_cycles(n, width, w // n, h, policy)
            cycles += done
        elif op == "KV_WRITE":
            r["kv_write"] += kv
            local = kv
            cycles += h.latency + ceil(kv, min(h.local, h.bus))
        elif op == "ATTENTION":
            r["kv_read"] += kv
            # One fetch per KV head group, broadcast to four queries.
            local = 2 * kv + 8 * n
            cycles += (
                h.latency + ceil(kv, min(h.local, h.bus)) + ceil(kv + 8 * n, h.local)
            )
            r["macs"] += 2 * n * (pos + 1)
            cycles += 2 * ceil(n * (pos + 1), h.mac) + ceil(5 * 32 * (pos + 1), h.mac)
        elif op not in ("TRACE", "HALT"):
            if w:
                cycles += h.latency + ceil(w, min(h.local, h.bus))
            local = 2 * w + 4 * n * (
                1 if op == "EMBED" else 3 if op in ("ADD", "MUL") else 2
            )
            cycles += ceil(local - w, h.local)
            cycles += ceil(
                n * dict(EMBED=1, NORM=5, ROPE=5, SILU=3, ADD=1, MUL=1)[op],
                h.decode if op == "EMBED" else h.mac,
            )
        if n:
            regs[d] = n
        r["local_bytes"] += local
        r["cycles"] += cycles
        if events is not None:
            events.append([pos, pc, op, start, start + cycles, w, kv, local])
    return dict(hardware=asdict(h), allocated=allocated, tokens=results)


def checked_stream(folder, model):
    check = json.loads((folder / "check.json").read_text())
    if check["model"] != SHA or sha(model) != SHA or check["layers"] != 36:
        raise ValueError("model")
    tokens = check["tokens"]
    if (
        not tokens
        or len(tokens) > 128
        or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
    ):
        raise ValueError("invalid tokens")
    if len(check["endpoints"]) != len(tokens) or check["instructions_per_token"] != 697:
        raise ValueError("coverage")
    for top, metrics in zip(check["argmax"], check["endpoints"], strict=True):
        if not (
            top == metrics["reference_top"]
            and 0 <= metrics["rmse"] <= 0.15
            and 0 <= metrics["maximum"] <= 2
            and 0.999 <= metrics["cosine"] <= 1.0000001
        ):
            raise ValueError("failed conformance")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    data = (folder / "stream.txt").read_bytes()
    return list(validate(data, tensors, check["tokens"]))


def replay(folder, model):
    stream = checked_stream(folder, model)
    events = []
    baseline = simulate(stream, Hardware(buffers=1), events)
    double = simulate(stream, Hardware(), events)
    for x, y in zip(baseline["tokens"], double["tokens"], strict=True):
        if x["cycles"] <= y["cycles"] or any(x[k] != y[k] for k in x if k != "cycles"):
            raise ValueError("overlap prediction failed")
    return dict(single=baseline, double=double), events


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    args = p.parse_args()
    result, events = replay(args.folder, args.model)
    with (args.folder / "timing.json").open("x") as f:
        json.dump(result, f, indent=2)
    with (args.folder / "events.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(events).encode(), mtime=0))
    print(result["double"]["tokens"][0])
