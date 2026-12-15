"""Registered P1 tile replay with nested block refill and arithmetic."""

from collections import Counter
from functools import cache
from itertools import product
import json
from simulations.p1_groups import load
from simulations.p1_timing import Hardware, ceil, simulate


@cache
def matrix(n, width, size, bus, slots, fused, shared):
    tiles, tail = divmod(n, 16)
    blocks, residual = divmod(width * 16, 256)
    if (
        tail
        or residual
        or size not in (144, 210)
        or slots not in (1, 2)
        or not tiles
        or not blocks
    ):
        raise ValueError("unsupported geometry")
    refill = ceil(size, 128)
    arithmetic = 2 if fused else 4
    dma = 12 + ceil(size * blocks, bus)
    service = blocks * arithmetic + (blocks if slots == 1 else 1) * refill + 1
    period = dma + service if shared else max(dma, service)
    duration = dma + service + (tiles - 1) * period

    # Check each distinct geometry with resource clocks, first inside a tile,
    # then across its ping-pong DMA slots. One output beat per 16 FP32 rows.
    free = [0] * slots
    read = compute = 0
    for i in range(blocks):
        read = max(read, free[i % slots]) + refill
        compute = max(compute, read) + arithmetic
        free[i % slots] = compute
    end = transfer = 0
    release = [0, 0]
    for t in range(tiles):
        transfer = max(transfer, release[t % 2], end if shared else 0) + dma
        end = max(transfer, end) + compute + ceil(16 * 4, 128)
        release[t % 2] = end
    if end != duration:
        raise ArithmeticError("schedule disagreement")
    return duration


def workload():
    stream = [r for r in load()[0] if r[0] == 0]
    events = []
    baseline = simulate(stream, Hardware(), events)
    token = baseline["tokens"][0]
    regs, shapes, counts = {}, Counter(), Counter()
    fixed = 0
    for (_, _, op, d, a, _, w, n, _), event in zip(stream, events, strict=True):
        if op == "MATVEC":
            width = regs[a]
            size, rem = divmod(w * 256, width * n)
            if rem or width % 256:
                raise ValueError("block payload")
            shapes[n, width, size] += 1
            counts[size] += width * n // 256
            fixed += 1 + ceil(width * 4, 128)
        else:
            fixed += event[4] - event[3]
        if n:
            regs[d] = n
    if (
        sum(shapes.values()) != 253
        or sum(counts.values()) * 256 + 2 * 4096 * 36 != token["macs"]
    ):
        raise ValueError("work mismatch")
    return shapes, counts, fixed, baseline["allocated"]


def run():
    shapes, counts, fixed, base = workload()
    rows = []
    for bus, fused, shared in product((32, 64, 128), (False, True), (False, True)):
        cycles = []
        for slots in (1, 2):
            cycles.append(
                fixed
                + sum(
                    freq * matrix(*shape, bus, slots, fused, shared)
                    for shape, freq in shapes.items()
                )
            )
        rows.append(
            dict(
                bus=bus,
                fused=fused,
                shared=shared,
                cycles=cycles,
                saving_pct=round(100 * (1 - cycles[1] / cycles[0]), 4),
            )
        )
    allocated = [base + s * 210 for s in (1, 2)]
    if max(allocated) > Hardware().capacity:
        raise ValueError("storage")
    return dict(
        blocks=dict(counts),
        matvec_bytes=sum(k * v for k, v in counts.items()),
        local_read_beats=2 * sum(counts.values()),
        allocated=allocated,
        fixed=fixed,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
