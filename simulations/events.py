"""Level T engineering model. All durations in cycles, capacities in bytes.

Single in-order dispatcher reserves whole operations, allowing overlap on
independent resources. Reservations never fill earlier gaps. Each register
owns a fixed slot in one single-port SRAM bank (register modulo banks).
Operands stream serially through that bank into private unit staging, then
compute/DMA runs, then writeback. Units remain occupied through writeback.
External transfers retire in program order to cover unknown address aliases.
No caches, implicit spills, clock conversion or measured hardware constants.
"""
from heapq import heappop, heappush


def _ceil(n, d):
    return (n + d - 1) // d


def simulate(rows, *, lanes=8, units=1, banks=4, bank_width=16, capacity=262144,
             bandwidth=32, latency=12, burst=32, queue=8, issue=1, dma=1):
    """Widths in bytes per cycle, lanes in scalar operations per unit cycle."""
    config = locals().copy()
    del config["rows"]
    if any(type(x) is not int or x <= 0 for x in config.values()):
        raise ValueError("configuration entries must be positive integers")
    slots, usage = {}, [0] * banks
    ready, readers = {}, {}
    ports = [0] * banks
    compute, transfers = [0] * units, [0] * dma
    events, pending = [], []
    tick = issued = bus = peak = queue_stalls = busy = 0
    external = payload = local = bank_wait = work = 0
    sizes = {}
    for row in rows:
        op, dst, src = row["op"], row["dst"], row["src"]
        n, w, size = row["bytes"], row["work"], row["size"]
        if (any(type(x) is not int or x < 0 for x in (n, w, size, *src))
                or type(dst) is not int or dst < -1
                or any(x not in ready for x in src)
                or (n > 0) != (op in ("LOAD", "STORE"))
                or (size > 0) != (dst >= 0)):
            raise ValueError(f"invalid trace at {row['pc']}")
        if dst >= 0:
            b = dst % banks
            usage[b] += max(0, size - slots.get(dst, 0))
            slots[dst] = max(size, slots.get(dst, 0))
            if usage[b] > capacity // banks:
                raise ValueError(f"SRAM bank {b} overflow")
        if issued == issue:
            tick += 1
            issued = 0
        if len(pending) == queue and pending[0] > tick:
            queue_stalls += pending[0] - tick
            tick = pending[0]
            issued = 0
        while pending and pending[0] <= tick:
            heappop(pending)
        issued += 1
        pool = transfers if n else compute
        unit = min(range(len(pool)), key=pool.__getitem__)
        dep = max([ready.get(dst, 0), readers.get(dst, 0),
                   *(ready[x] for x in src)])
        if op in ("HALT", "BARRIER"):
            dep = max(dep, max(pending, default=0))
        start = t = max(tick, dep, pool[unit])
        accesses = []
        for reg in src:
            b = reg % banks
            bank_wait += max(0, ports[b] - t)
            t = max(t, ports[b])
            end = t + _ceil(sizes[reg], bank_width)
            accesses.append(["read", reg, b, t, end, sizes[reg]])
            ports[b] = t = end
            readers[reg] = max(readers.get(reg, 0), t)
            local += sizes[reg]
        moved = _ceil(n, burst) * burst
        if n:
            t = max(t + latency, bus)
            bus = t + _ceil(moved, bandwidth)
            t = bus
            external += moved
            payload += n
        cost = max(int(not n), _ceil(w, lanes))
        t += cost
        work += w
        if not n:
            busy += cost
        if dst >= 0:
            b = dst % banks
            bank_wait += max(0, ports[b] - t)
            t = max(t, ports[b])
            end = t + _ceil(size, bank_width)
            accesses.append(["write", dst, b, t, end, size])
            ports[b] = ready[dst] = t = end
            sizes[dst] = size
            local += size
        pool[unit] = t
        events.append(dict(pc=row["pc"], op=op, issue=tick, start=start, end=t,
                           dependency=dep, unit=unit, engine="dma" if n else "compute",
                           accesses=accesses, external_bytes=moved, work=w))
        heappush(pending, t)
        peak = max(peak, len(pending))
        if op in ("HALT", "BARRIER"):
            tick, issued = t, 0
    return dict(config=config, cycles=max(pending, default=0), events=events,
                external_bytes=external, payload_bytes=payload, sram_bytes=local,
                allocated_bytes=sum(usage), peak_queue=peak, queue_stalls=queue_stalls,
                bank_wait=bank_wait, compute_cycles=busy, work=work)
