"""Private phases and matrix service on a common checked P1 workload."""

from collections import Counter
import json
from functools import lru_cache
from simulations.p1_reuse import ARCHIVE, read
from simulations.sharing_tiles import ceil, tile, duration, events

NAMES = "HALT EMBED MATVEC NORM ROPE KV_WRITE ATTENTION ADD MUL SILU TRACE".split()


@lru_cache(None)
def workload():
    rows = read(ARCHIVE / "stream.txt")[: 3 * 697]
    if len(rows) != 3 * 697:
        raise ValueError("coverage")
    regs = {}
    slots = {}
    matrices = []
    phases = [[] for _ in range(3)]
    gain = 0
    for i, (p, _, pc, code, d, a, b, key, w, n, kv) in enumerate(rows):
        if (p, pc) != divmod(i, 697):
            raise ValueError("program order")
        if not pc:
            regs = {}
        op = NAMES[code]
        if op == "MATVEC":
            if w % n:
                raise ValueError("packed stride")
            if p == 0:
                matrices.append((n, regs[a], w // n))
        else:
            phases[p].append((op, w, n, kv))
        if op == "NORM":
            gain = max(gain, w)
        if n:
            regs[d] = n
            slots[d] = max(slots.get(d, 0), 4 * n)
    if len(matrices) != 253:
        raise ValueError("matrix count")
    return Counter(matrices), phases, sum(slots.values()), gain


def storage(h):
    matrices, phases, vector, gain = workload()
    width = max(w for n, w, s in matrices)
    stride = max(s for n, w, s in matrices)
    alloc = dict(
        registers=4 * vector,
        inputs=4 * width * 4,
        packed=3 * h.rows * stride,
        decoded=4 * h.rows * width,
        gain=gain,
        kv=max(x[-1] for phase in phases for x in phase),
        scores=32 * 3 * 4,
        program=2 + 6 * 697,
        table=121 * 8,
        descriptors=4 * 64,
    )
    return dict(
        components=alloc,
        total=sum(alloc.values()),
        capacity=h.capacity,
        legal=sum(alloc.values()) <= h.capacity,
    )


@lru_cache(None)
def private(h, p):
    return private_ops(h, p, workload()[1][p])


def private_ops(h, p, instructions):
    r = Counter()
    for op, w, n, k in instructions:
        cost = 1
        local = 0
        if w or k:
            cost += h.latency + ceil(w + k, min(h.local, h.bus))
        if op == "KV_WRITE":
            local = k
            r["kv_write"] += k
        elif op == "ATTENTION":
            r["kv_read"] += k
            r["macs"] += 2 * n * (p + 1)
            local = 2 * k + 8 * n
            cost += (
                ceil(local - k, h.local)
                + 2 * ceil(n * (p + 1), h.lanes)
                + ceil(160 * (p + 1), h.lanes)
            )
        elif op not in ("TRACE", "HALT"):
            local = 2 * w + 4 * n * (
                1 if op == "EMBED" else 3 if op in ("MUL", "ADD") else 2
            )
            cost += ceil(local - w, h.local) + ceil(
                n * dict(EMBED=1, NORM=5, ROPE=5, SILU=3, MUL=1, ADD=1)[op], h.lanes
            )
        r.update(dict(model=w, private=cost, local=local, ops=1))
    return r


@lru_cache(None)
def matrices(h, batch):
    return matrix_ops(h, batch, workload()[0])


def matrix_ops(h, batch, shapes):
    r = Counter()
    for (n, width, stride), repeats in shapes.items():
        if n % h.rows:
            raise ValueError("ragged tile")
        t = tile(h, width, stride, batch)
        count = n // h.rows
        work = duration(t, count)
        read = batch * (1 + ceil(4 * width, h.local))
        local = batch * 4 * (width + n) + count * (t["model"] + t["packed_reads"])
        r.update(
            dict(
                matrix=repeats * (work + read),
                local=repeats * local,
                ops=repeats * batch,
                tiles=count * repeats,
                input_load=read * repeats,
                compute_wait=repeats * (work - count * t["service"]),
            )
        )
        for k, v in t.items():
            r[k] += repeats * count * v
    return r


def account(h, ages):
    if not ages or any(type(p) is not int or not 0 <= p <= 2 for p in ages):
        raise ValueError("position")
    return _account(h, ages).copy()


@lru_cache(None)
def _account(h, ages):
    if not storage(h)["legal"]:
        raise ValueError("capacity")
    r = matrices(h, len(ages)).copy()
    for p in ages:
        r.update(private(h, p))
    r["cycles"] = r["matrix"] + r["private"]
    r["external"] = r["model"] + r["kv_read"] + r["kv_write"]
    r["matrix_operand_reads"] = 8 * matrices(h, len(ages))["macs"]
    if r["ops"] != 697 * len(ages):
        raise ValueError("missing work")
    return r


def validate(h):
    checks = 0
    for n, w, s in workload()[0]:
        for b in range(1, 2 if h.mode == "isolated" else 5):
            t = tile(h, w, s, b)
            for *_, end in events(t, n // h.rows):
                pass
            if end != duration(t, n // h.rows):
                raise ValueError("tile recurrence")
            checks += 1
    if h.bus == 32 and h.rows == 16:
        prior = json.loads((ARCHIVE / "timing.json").read_text())["double"]["tokens"]
        for p in range(3):
            r = account(h, (p,))
            for k, v in prior[p].items():
                if r[dict(local_bytes="local", weights="model").get(k, k)] != v:
                    raise ValueError(f"{p} baseline drift {k}")
    return checks
