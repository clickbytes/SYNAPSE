"""P1 decoded data paths with explicit per-beat producer/consumer timing."""

from functools import cache
from itertools import product
import json
from simulations.block_service import workload
from simulations.latches import tile
from simulations.p1_timing import Hardware, ceil


def beats(blocks, mode, width):
    """Yield (first weight, capture cycle, consumption cycle), zero based."""
    if (
        width not in (128, 256, 512)
        or mode not in ("shared", "separate", "forward")
        or blocks < 1
    ):
        raise ValueError("invalid path")
    length = 1024 // width
    raw = [0, 0]
    fp = [0, 0]
    refill = producer = consumer = 0
    for i in range(blocks):
        slot = i % 2
        refill = max(refill, raw[slot]) + 2
        write = max(refill, producer, fp[slot])
        if mode == "shared":
            write = max(write, consumer)
        producer = write + length
        raw[slot] = producer
        if mode == "forward":
            read = write + 1
            if read < consumer:
                raise ArithmeticError("forwarding overflow")
        else:
            read = max(producer, consumer)
            fp[slot] = read + length
        consumer = read + length
        for j in range(length):
            yield i * 256 + j * width // 4, write + j, read + j


@cache
def service(blocks, mode, width):
    last_write = last_read = -1
    count = 0
    for tag, write, read in beats(blocks, mode, width):
        if tag != count or write <= last_write or read <= max(write, last_read):
            raise ArithmeticError("ordering")
        if mode == "forward" and (read != write + 1 or write < last_read):
            raise ArithmeticError("forwarding lifetime")
        if mode == "shared" and tag % 256 == 0 and write <= last_read:
            raise ArithmeticError("port collision")
        last_write, last_read = write, read
        count += width // 4
    if count != blocks * 256:
        raise ArithmeticError("payload")
    cycles = last_read + 2  # include final read and writeback
    if mode == "separate" and width == 512 and cycles != tile(blocks, 2, 2, True, 2):
        raise ArithmeticError("C-0099 drift")
    return cycles


def run():
    shapes, counts, fixed, base = workload()
    rows = []
    for bus, mode, width in product(
        (32, 64, 128), ("shared", "separate", "forward"), (128, 256, 512)
    ):
        slots = 420 + (width if mode == "forward" else 2048)
        if base + slots > Hardware().capacity:
            raise ValueError("storage")
        cycles = fixed
        for (n, k, size), freq in shapes.items():
            blocks = k // 16
            dma = 12 + ceil(blocks * size, bus)
            compute = service(blocks, mode, width)
            cycles += freq * (dma + compute + (n // 16 - 1) * max(dma, compute))
        rows.append(
            dict(
                bus=bus,
                mode=mode,
                width=width,
                aggregate=width * (2 if mode == "separate" else 1),
                slot_bytes=slots,
                cycles=cycles,
            )
        )
    return dict(
        base_bytes=base, fp_payload_bytes=sum(counts.values()) * 1024, rows=rows
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
