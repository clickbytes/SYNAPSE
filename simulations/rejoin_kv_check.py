"""Independent event replay of one online ATTENTION, excluding KV_WRITE."""


def _transfer(size, width):
    return 12 + (size + width - 1) // width


def explicit(n, bus, nearby, workers, recurrence, buffers):
    """Replay FIFO chunks with private slot ownership through worker completion.

    n includes the newly appended position. The serialized query and result
    transfers belong to wall time and link traffic, outside chunk DMA busy time.
    """
    if (
        any(type(v) is not int for v in (n, bus, workers, recurrence, buffers))
        or not 1 <= n <= 40960
        or bus <= 0
        or type(nearby) is not bool
        or workers <= 0
        or recurrence <= 0
        or buffers not in (1, 2)
    ):
        raise ValueError("invalid online attention configuration")

    waves = (32 + workers - 1) // workers
    head_cycles = 2 + 128 * recurrence + 32 + 3 * 128
    position_cycles = 8192 // 128 + waves * head_cycles
    width = 64 if nearby else min(64, bus)
    release = [0] * buffers
    dma_end = worker_end = 0
    chunks = read_bytes = dma_busy = compute_busy = 0
    for first in range(0, n, 4):
        slot = chunks % buffers
        positions = min(4, n - first)
        payload = positions * 8192
        duration = _transfer(payload, width)
        # The staging write is streamed with the DMA. The local interface
        # can accept 128 bytes per cycle, at least the backing read rate.
        dma_end = max(dma_end, release[slot]) + duration
        work = positions * position_cycles
        worker_end = max(worker_end, dma_end) + work
        release[slot] = worker_end
        chunks += 1
        read_bytes += payload
        dma_busy += duration
        compute_busy += work

    cycles = 1 + 32768 // 128 + worker_end + waves * 128 * 8
    if nearby:
        cycles += 2 * _transfer(16384, bus)
    return dict(
        cycles=cycles,
        read_bytes=read_bytes,
        link_bytes=32768 if nearby else read_bytes,
        chunks=chunks,
        dma_busy=dma_busy,
        compute_busy=compute_busy,
    )
