"""P1 whole-block latches. Times are exclusive endpoints in cycles."""

from functools import cache
from itertools import product
import json
from simulations.block_service import workload, matrix
from simulations.p1_timing import Hardware, ceil


def schedule(blocks, packed, decoded, early, mac):
    if packed not in (1, 2) or decoded not in (1, 2) or mac not in (2, 4) or blocks < 1:
        raise ValueError("invalid pipeline")
    raw = [0] * packed
    fp = [0] * decoded
    read_end = decode_end = mac_end = 0
    for i in range(blocks):
        p, d = i % packed, i % decoded
        read = max(read_end, raw[p])
        read_end = read + 2
        decode = max(read_end, decode_end, fp[d])
        decode_end = decode + 2
        start = max(decode_end, mac_end)
        mac_end = start + mac
        raw[p] = decode_end if early else mac_end
        fp[d] = mac_end
        yield read, decode, start, mac_end


@cache
def tile(blocks, packed, decoded, early, mac):
    *_, end = list(schedule(blocks, packed, decoded, early, mac))[-1]
    return end + 1


def run():
    shapes, counts, fixed, base = workload()
    rows = []
    for bus, mac in product((32, 64, 128), (2, 4)):
        cases = []
        for p, d, early in product((1, 2), (1, 2), (False, True)):
            storage = p * 210 + d * 1024
            if base + storage > Hardware().capacity:
                raise ValueError("capacity")
            cycles = fixed
            for (n, width, size), freq in shapes.items():
                blocks = width // 16
                dma = 12 + ceil(blocks * size, bus)
                service = tile(blocks, p, d, early, mac)
                step = dma + service + (n // 16 - 1) * max(service, dma)
                if (
                    not early
                    and d == 1
                    and mac == 2
                    and step != matrix(n, width, size, bus, p, False, False)
                ):
                    raise ArithmeticError("C-0098 mismatch")
                cycles += freq * step
            cases.append(
                dict(
                    packed=p, decoded=d, early=early, slot_bytes=storage, cycles=cycles
                )
            )
        for x in cases:
            x["pareto"] = not any(
                y["cycles"] <= x["cycles"]
                and y["slot_bytes"] <= x["slot_bytes"]
                and (y["cycles"], y["slot_bytes"]) != (x["cycles"], x["slot_bytes"])
                for y in cases
            )
        rows.append(dict(bus=bus, mac=mac, cases=cases))
    return dict(
        base_bytes=base, fp_bytes_each_direction=sum(counts.values()) * 1024, rows=rows
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
