"""P1 context rotation. Times are cycle boundaries, captures take one cycle."""

from functools import cache
from itertools import product
import json
import numpy as np
from simulations.block_service import workload
from simulations.p1_timing import ceil, Hardware
from simulations.reduction import tile


def events(width, r, shared):
    if width <= 0 or width % 256 or r not in (1, 2, 4, 8):
        raise ValueError("geometry")
    free = [0] * (2 * r)
    ready = [0] * 16
    refill = producer = issue = group = 0
    for base in range(0, 16, r):
        for col in range(width // 256):
            for half in range(2):
                for lane in range(r):
                    row = base + lane
                    slot = group % 2 * r + lane
                    start = None
                    if half == 0:
                        start = max(refill, free[slot])
                        if shared:
                            start = max(start, producer, issue - 2)
                        refill = start + 2
                    capture = max(producer, issue, refill if half == 0 else 0)
                    producer = capture + 1
                    issue = max(producer, ready[row])
                    ready[row] = issue + 4
                    if half:
                        free[slot] = producer
                    yield row, 2 * col + half, slot, start, capture, issue
            group += 1


@cache
def verify(width, r, shared):
    rng = np.random.default_rng(17)
    w = rng.standard_normal((16, width), dtype=np.float32)
    x = rng.standard_normal(width, dtype=np.float32)
    products = (w * x).reshape(16, -1, 128)
    while products.shape[-1] > 1:
        products = products[..., ::2] + products[..., 1::2]
    sums = products[..., 0]
    reference = np.zeros(16, dtype=np.float32)
    for col in sums.T:
        reference += col
    out = np.zeros_like(reference)
    tags = [0] * 16
    live = {}
    prev = -1
    for row, k, slot, start, capture, issue in events(width, r, shared):
        if k != tags[row] or capture < prev or issue <= capture:
            raise ArithmeticError("order")
        if start is not None:
            if slot in live:
                raise ArithmeticError("overwrite")
            live[slot] = (row, k)
        elif live.pop(slot) != (row, k - 1):
            raise ArithmeticError("wrong block")
        tags[row] += 1
        prev = issue
        out[row] += sums[row, k]
    if live or tags != [width // 128] * 16:
        raise ArithmeticError("coverage")
    np.testing.assert_array_equal(reference.view("u4"), out.view("u4"))
    result = prev + 13, prev - 3 - (sum(tags) - 1)
    if r == 1 and not shared and result != tile(width, 4):
        raise ArithmeticError("C-0101 drift")
    return result


def run():
    shapes, counts, fixed, base = workload()
    rows = []
    for bus, shared, r in product((32, 64, 128), (False, True), (1, 2, 4, 8)):
        cycles = fixed
        stalls = 0
        storage = 2 * r * 210 + 512 + 16 * 4
        if base + storage > Hardware().capacity:
            raise ValueError("capacity")
        for (n, width, size), freq in shapes.items():
            dma = 12 + ceil(width // 16 * size, bus)
            service, wait = verify(width, r, shared)
            stalls += freq * (n // 16) * wait
            cycles += freq * (dma + service + (n // 16 - 1) * max(service, dma))
        rows.append(
            dict(
                bus=bus,
                shared=shared,
                contexts=r,
                bytes_extra=storage,
                cycles=cycles,
                stalls=stalls,
            )
        )
    return dict(
        widths=sorted({w for _, w, _ in shapes}),
        beats=2 * sum(counts.values()),
        base=base,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
