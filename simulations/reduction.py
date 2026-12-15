"""P1 row-major projection recurrence with elastic forwarding."""

from functools import cache
from itertools import product
import json
from simulations.block_service import workload
from simulations.p1_timing import ceil


def admissions(width, latency):
    if width <= 0 or width % 256 or latency not in (1, 2, 4):
        raise ValueError("invalid geometry")
    raw = [0, 0]
    refill = producer = consumer = 0
    ready = [0] * 16
    for block in range(width // 16):
        slot = block % 2
        refill = max(refill, raw[slot]) + 2
        for half in range(2):
            tag = 2 * block + half
            row = tag // (width // 128)
            # Replace the registered beat only when its predecessor leaves.
            capture = max(refill, producer, consumer)
            producer = capture + 1
            consumer = max(producer, ready[row])
            ready[row] = consumer + latency
            yield tag, capture, consumer, consumer + 8 + latency
        raw[slot] = producer


@cache
def tile(width, latency):
    issued = last_end = last_issue = 0
    for tag, capture, issue, end in admissions(width, latency):
        if tag != issued or capture < last_issue or issue <= capture or end <= last_end:
            raise ArithmeticError("transport")
        if tag % (width // 128) and issue + 8 < last_end:
            raise ArithmeticError("recurrence")
        last_end, last_issue = end, issue
        issued += 1
    if issued * 128 != width * 16:
        raise ArithmeticError("coverage")
    return last_end + 1, last_issue - 3 - (issued - 1)


def run():
    shapes, counts, fixed, _ = workload()
    rows = []
    for bus, latency in product((32, 64, 128), (1, 2, 4)):
        cycles = fixed
        stalls = 0
        for (n, width, size), freq in shapes.items():
            dma = 12 + ceil(width // 16 * size, bus)
            service, wait = tile(width, latency)
            stalls += freq * (n // 16) * wait
            cycles += freq * (dma + service + (n // 16 - 1) * max(service, dma))
        rows.append(
            dict(bus=bus, latency=latency, cycles=cycles, admission_stalls=stalls)
        )
    return dict(beats=2 * sum(counts.values()), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
