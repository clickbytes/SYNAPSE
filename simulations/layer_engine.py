"""Layer-level lockstep schedule. Per-interface transfers include startup."""

from dataclasses import dataclass
from itertools import product
from functools import lru_cache
import json
from simulations.layer_audit import ROOT

# phase, previous KV positions, new positions, independent requests, bus, KV scalar bytes
ENGINEERING = (("prefill", 0, 4, 1, 32, 4), ("decode", 3, 1, 1, 128, 4))
TRAIN = (
    ("prefill", 0, 16, 1, 32, 4),
    ("prefill", 0, 64, 1, 128, 4),
    ("decode", 127, 1, 1, 32, 4),
    ("decode", 4095, 1, 4, 128, 4),
)
VALID = (("prefill", 0, 32, 2, 64, 4), ("decode", 511, 1, 2, 64, 2))
FINAL = (("prefill", 0, 48, 1, 96, 4), ("decode", 2047, 1, 3, 48, 4))


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Chip:
    kv: bool
    weights: bool
    columns: bool
    threads: bool
    reuse: bool
    eight: bool
    multicast: bool
    double: bool

    @classmethod
    def parse(cls, key):
        if len(key) != 8 or set(key) - set("01") or key[3:5] == "01":
            raise ValueError("invalid design")
        return cls(*(x == "1" for x in key))


def space():
    return ["".join(x) for x in product("01", repeat=8) if x[3] >= x[4]]


@lru_cache(None)
def layers():
    records = json.loads((ROOT / "numeric.json").read_text())["records"]
    if len(records) != 36:
        raise ValueError("layer coverage")
    return [x["tensors"] for x in records]


def plan(key, case, tensors, detail=False):
    """Single layer, start and finish at the controller activation boundary."""
    chip = Chip.parse(key)
    phase, prior, tokens, batch, width, kv = case
    if (
        phase not in ("prefill", "decode")
        or min(tokens, batch, width) < 1
        or kv not in (2, 4)
        or prior < 0
        or (phase == "decode" and tokens != 1)
    ):
        raise ValueError("workload")
    n = 8 if chip.eight else 4
    ports = 256 // n
    per = 1024 // n
    split = chip.weights or chip.kv
    # Reserve one eighth for scalar/vector control. Split remaining lanes across sites.
    compute = per * 7 // 8 // (2 if split and not (chip.kv and chip.weights) else 1)
    vector = per // 8
    slots = 1 + int(chip.double)
    active = min(batch, 4 if chip.threads else 1)
    # Private intermediates per live token and bounded score tiles, in bytes.
    live = active * min(4, tokens)
    scratch = (
        live * (4 * (3 * 2560 + 4096 + 2 * 1024 + 2 * 9728 + 32 * 128) + 256)
        + slots * 64 * 9728 // 256 * 210
        + active * 128 * 2048 * kv // n
        + 65536
    )
    if scratch > 32 * 1024**2 // n:
        raise ValueError("scratch")
    ticks = backing = link = local = control = macs = 0
    events = []

    def stage(op, count, mem=0, wire=0, buf=0, work=0, commands=1):
        nonlocal ticks, backing, link, local, control, macs
        d = commands * 16
        duration = count + 4 + ceil(d, 16)
        for size, rate in ((mem, 256), (wire, width), (buf, 1024)):
            if size:
                duration += 4 + ceil(size, rate)
        if detail:
            events.append(
                dict(
                    op=op,
                    start=ticks,
                    end=ticks + duration,
                    backing=mem,
                    link=wire,
                    local=buf,
                    control=d,
                    macs=work,
                )
            )
        ticks += duration
        backing += mem
        link += wire
        local += buf
        macs += work
        control += d

    def vector_op(op, values, steps, traffic, gain=None):
        size = tensors[gain]["bytes"] if gain else 0
        stage(op, ceil(values * steps, n * vector), size, size, traffic + 2 * size)

    def matrix(name, m):
        record = tensors[name]
        rows, cols = record["shape"]
        blocks = cols // 256
        if (
            cols % 256
            or rows % n
            or record["bytes"] != rows * blocks * record["block_bytes"]
        ):
            raise ValueError("matrix shape")
        c = chip.columns
        owner_blocks = ceil(blocks, n) if c else blocks
        height = rows if c else rows // n
        users = m if chip.reuse else 1
        passes = m // users
        fan = 1 if c or chip.multicast else n
        inputs = m * cols * 4
        stage(
            name + " distribute",
            0,
            wire=inputs * fan,
            buf=inputs * (1 + (1 if c else n)),
            commands=n,
        )

        # One tile per owner per wave. Ping-pong overlaps backing service only
        # with previous compute, and only if fabric is not needed for weights.
        def wave(h):
            size = h * owner_blocks * record["block_bytes"]
            actual = h * blocks * record["block_bytes"] * (1 if c else n)
            dma = 4 + ceil(size, ports)
            wire = 0 if chip.weights else 4 + ceil(actual, width)
            ops = h * owner_blocks * 256
            local_bytes = 2 * actual + users * 4 * ((cols if c else cols * n) + h * n)
            rest = (
                4
                + ceil(local_bytes, 1024)
                + wire
                + ceil(ops * (users + 1), compute)
                + 4
                + n
            )
            return dma, rest, actual, local_bytes

        groups, tail = divmod(height, 64)
        nonlocal ticks, backing, link, local, control, macs
        first = ticks
        prev = 0
        total_mem = total_buf = total_control = 0

        def issue(h, reps):
            nonlocal ticks, prev, total_mem, total_buf, total_control
            if not h or not reps:
                return
            dma, rest, size, buf = wave(h)
            overlap = chip.double and chip.weights
            ticks += dma + rest - (min(prev, dma) if overlap else 0)
            ticks += (reps - 1) * (max(dma, rest) if overlap else dma + rest)
            prev = rest
            total_mem += size * reps
            total_buf += buf * reps
            total_control += n * 16 * reps

        for _ in range(passes):
            prev = 0
            if detail:
                bus = ticks
                free = [ticks] * (slots if chip.weights else 1)
                for i in range(groups + bool(tail)):
                    dma, rest, size, buf = wave(64 if i < groups else tail)
                    slot = i % len(free)
                    bus = max(bus, free[slot]) + dma
                    ticks = max(bus, ticks) + rest
                    free[slot] = ticks
                    total_mem += size
                    total_buf += buf
                    total_control += n * 16
            else:
                issue(64, groups)
                issue(tail, 1)
        if total_mem != record["bytes"] * passes:
            raise ArithmeticError("weight coverage")
        backing += total_mem
        local += total_buf
        control += total_control
        macs += rows * cols * m
        moved = 0 if chip.weights else total_mem
        link += moved
        if detail:
            events.append(
                dict(
                    op=name,
                    start=first,
                    end=ticks,
                    backing=total_mem,
                    link=moved,
                    local=total_buf,
                    control=total_control,
                    macs=rows * cols * m,
                )
            )
        outputs = rows * m * 4
        parts = n if c else 1
        stage(
            name + " reduce" if c else name + " gather",
            ceil((parts - 1) * rows * m, vector),
            wire=outputs * parts,
            buf=outputs * (parts + 1),
            commands=n,
        )

    for r in range(0, batch, active):
        b = min(active, batch - r)
        for t in range(0, tokens, 4):
            q = min(4, tokens - t)
            m = b * q
            d = 2560 * m
            stage(
                "admit input",
                0,
                wire=d * 4,
                buf=d * 4 + 256 * b,
                commands=16 * b if chip.threads else 1,
            )
            vector_op("RMSNorm", d, 4, 8 * d, "attn_norm")
            for name in ("attn_q", "attn_k", "attn_v"):
                matrix(name, m)
            for name, dim in (("attn_q_norm", 4096), ("attn_k_norm", 1024)):
                vector_op(name, m * dim, 4, 8 * m * dim, name)
            vector_op("RoPE", 5120 * m, 5, 12 * 5120 * m)
            for j in range(q):
                length = prior + t + j + 1
                append = b * 2048 * kv
                stage(
                    "KV append",
                    ceil(2048 * b, n * vector) if kv == 2 else 0,
                    append,
                    append,
                    2048 * b * 4,
                )
                if chip.kv:
                    stage(
                        "query broadcast to KV owners", 0, wire=b * 16384, buf=b * 32768
                    )
                for pos in range(0, length, 128):
                    history = min(128, length - pos)
                    scores = b * 32 * history
                    chunk = b * history * 2048 * kv
                    stage(
                        "KV read",
                        ceil(scores * 64, n * vector) if kv == 2 else 0,
                        chunk,
                        0 if chip.kv else chunk,
                        2 * chunk,
                    )
                    stage(
                        "QK",
                        ceil(scores * 128, n * compute),
                        buf=b * 16384 + scores * 4,
                        work=scores * 128,
                    )
                    vector_op("causal bound and online softmax", scores, 8, 8 * scores)
                    stage(
                        "AV and merge",
                        ceil(scores * 128, n * compute)
                        + ceil(b * 4096 * 2, n * vector),
                        buf=scores * 4 + b * 32768,
                        work=scores * 128,
                    )
                if chip.kv:
                    stage("return attention", 0, wire=b * 16384, buf=b * 32768)
            matrix("attn_output", m)
            vector_op("attention residual", d, 1, 12 * d)
            vector_op("post RMSNorm", d, 4, 8 * d, "ffn_norm")
            for name in ("ffn_gate", "ffn_up"):
                matrix(name, m)
            vector_op("SiLU and multiply", 9728 * m, 6, 12 * 9728 * m)
            matrix("ffn_down", m)
            vector_op("final residual", d, 1, 12 * d)
            stage(
                "deliver output",
                0,
                wire=4 * d,
                buf=4 * d + 256 * b,
                commands=16 * b if chip.threads else 1,
            )
    return dict(
        cycles=ticks,
        backing=backing,
        link=link,
        local=local,
        control=control,
        macs=macs,
        scratch=scratch,
        events=events,
    )


FIELDS = ("cycles", "backing", "link", "local", "control", "macs")


def stack(key, case, depth=36, detail=False, capacity=8 * 1024**3):
    if depth not in (1, 2, 4, 36):
        raise ValueError("depth")
    tensors = layers()[:depth]
    weights = sum(t["bytes"] for layer in tensors for t in layer.values())
    _, prior, tokens, batch, _, kv = case
    if weights + depth * (prior + tokens) * batch * kv * 2048 > capacity:
        raise ValueError("backing capacity")
    cache = {}
    rows = []
    for layer in tensors:
        shape = tuple(
            (name, tuple(v["shape"]), v["block_bytes"]) for name, v in layer.items()
        )
        if detail or shape not in cache:
            cache[shape] = plan(key, case, layer, detail)
        rows.append(cache[shape])
    return rows


def total(rows):
    return dict(
        **{k: sum(r[k] for r in rows) for k in FIELDS},
        scratch=max(r["scratch"] for r in rows),
    )


def evaluate(key):
    cases = [total(stack(key, c)) for c in TRAIN]
    return tuple(sum(x[k] for x in cases) for k in FIELDS[:3])
