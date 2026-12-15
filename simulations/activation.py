"""Single-port packed banks with finite activation service."""

from functools import cache
from itertools import product
import json
from simulations.block_service import workload
from simulations.p1_timing import Hardware, ceil


def schedule(width, r, path, reuse):
    if (
        width <= 0
        or width % 256
        or r not in (1, 2, 4, 8)
        or path not in (64, 128, 256, 512)
    ):
        raise ValueError("geometry")
    raw = [0, 0]
    act = [0, 0]
    ready = [0] * 16
    fill = load = producer = issue = group = fetch = 0
    for base in range(0, 16, r):
        for col in range(width // 256):
            bank = group % 2
            start = max(fill, raw[bank])
            fill = start + 2 * r
            for half in range(2):
                k = 2 * col + half
                for lane in range(r):
                    row = base + lane
                    if not reuse or lane == 0:
                        slot = fetch % 2
                        begin = max(load, act[slot])
                        load = begin + 512 // path
                        fetch += 1
                    capture = max(fill, producer, issue)
                    producer = capture + 1
                    issue = max(producer, ready[row], load)
                    ready[row] = issue + 4
                    act[slot] = issue + 1
                    yield row, k, bank, start, slot, begin, capture, issue
            raw[bank] = producer
            group += 1


@cache
def tile(width, r, path, reuse):
    tags = [0] * 16
    bank_end = [0, 0]
    act_end = [0, 0]
    fill = load = last = fetch = 0
    for row, k, bank, start, slot, begin, capture, issue in schedule(
        width, r, path, reuse
    ):
        if row % r == 0 and k % 2 == 0:
            if start < max(fill, bank_end[bank]):
                raise ArithmeticError("packed port")
            fill = start + 2 * r
        if not reuse or row % r == 0:
            if begin < max(load, act_end[slot]):
                raise ArithmeticError("activation port")
            load = begin + 512 // path
            fetch += 1
        if (
            k != tags[row]
            or capture < max(fill, last)
            or issue < max(load, capture + 1)
        ):
            raise ArithmeticError("ordering")
        tags[row] += 1
        bank_end[bank] = capture + 1
        act_end[slot] = issue + 1
        last = issue
    if tags != [width // 128] * 16 or fetch * (r if reuse else 1) != sum(tags):
        raise ArithmeticError("coverage")
    return last + 13, fetch * 512


def run():
    shapes, counts, fixed, base = workload()
    rows = []
    for bus, path, reuse, r in product(
        (32, 64, 128), (64, 128, 256, 512), (False, True), (1, 2, 4, 8)
    ):
        cycles = fixed
        traffic = 0
        storage = 420 * r + 512 + 64 + 1024
        if base + storage > Hardware().capacity:
            raise ValueError("storage")
        for (n, width, size), freq in shapes.items():
            dma = 12 + ceil(width // 16 * size, bus)
            service, payload = tile(width, r, path, reuse)
            traffic += freq * (n // 16) * payload
            cycles += freq * (dma + service + (n // 16 - 1) * max(service, dma))
        rows.append(
            dict(
                bus=bus,
                path=path,
                reuse=reuse,
                r=r,
                extra_bytes=storage,
                activation_bytes=traffic,
                cycles=cycles,
            )
        )
    return dict(
        base_bytes=base, packed_bytes=sum(k * v for k, v in counts.items()), rows=rows
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
