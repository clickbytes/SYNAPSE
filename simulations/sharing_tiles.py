"""One streaming matrix engine with interchangeable sharing points."""

from dataclasses import dataclass
from functools import lru_cache


def ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Machine:
    mode: str
    bus: int
    local: int = 128
    store: int = 128
    lanes: int = 128
    rows: int = 16
    latency: int = 12
    capacity: int = 4194304

    def __post_init__(self):
        if self.mode not in ("isolated", "packed", "decoded") or any(
            type(v) is not int or v <= 0 for k, v in vars(self).items() if k != "mode"
        ):
            raise ValueError("invalid provision")


@lru_cache(None, typed=True)
def tile(h, width, stride, batch):
    if (
        type(batch) is not int
        or not 1 <= batch <= 4
        or (batch > 1 and h.mode == "isolated")
    ):
        raise ValueError("group")
    if (
        width <= 0
        or width % 256
        or stride not in (144 * (width // 256), 210 * (width // 256))
    ):
        raise ValueError("packed row")
    size = h.rows * width
    payload = h.rows * stride
    direct = batch == 1 or h.mode == "packed"
    times = batch if direct else 1
    dma = h.latency + ceil(payload, min(h.bus, h.local))
    load = times * ceil(payload, h.local)
    decode = times * ceil(size, h.lanes)
    staging = 0 if direct else (1 + batch) * ceil(size * 4, h.store)
    mac = batch * ceil(size, h.lanes)
    commit = batch * ceil(h.rows * 4, h.local)
    service = load + decode + staging + mac + commit
    return dict(
        dma=dma,
        service=service,
        load=load,
        decode=decode,
        staging=staging,
        mac=mac,
        commit=commit,
        model=payload,
        packed_reads=payload * times,
        decoded_bytes=0 if direct else (1 + batch) * size * 4,
        macs=batch * size,
    )


def events(t, count):
    dma = alu = 0
    free = [0, 0]
    for i in range(count):
        begin = max(free[i % 2], dma)
        dma = begin + t["dma"]
        execute = max(dma, alu)
        alu = execute + t["service"]
        free[i % 2] = alu
        yield begin, dma, execute, alu


def duration(t, count):
    if count < 1:
        raise ValueError("tile count")
    return t["dma"] + t["service"] + (count - 1) * max(t["dma"], t["service"])
