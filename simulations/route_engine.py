"""Projection traffic on rooted physical paths with serialized depth rounds."""

from collections import Counter
from functools import lru_cache
from simulations.layer_engine import space, stack, total, ceil

TOPO = ("bus", "ring", "tree", "mesh")
FINAL = (("prefill", 0, 24, 2, 48, 4), ("decode", 3071, 1, 2, 96, 4))


def keys():
    return [
        k + format(t, "02b") + r
        for k in space()
        for t in range(4)
        for r in ("01" if k[2] == "1" else "0")
    ]


def parent(i, n, top):
    if top == "ring":
        return i - 1
    if top in ("tree", "bus"):
        return (i - 1) // 2
    if top == "mesh":
        width = 3 if n == 8 else 2
        return i - 1 if i % width else i - width
    raise ValueError(top)


@lru_cache(None)
def route(n, top, width, latency, payload, broadcast, combine, shards=()):
    """Controller 0 and n owners. Reverse paths collect. Each node except root owns one input."""
    if n not in (4, 8) or min(payload, width, latency) < 1 or (broadcast and combine):
        raise ValueError("invalid transfer")
    if shards and (
        len(shards) != n or sum(shards) != payload * n or broadcast or combine
    ):
        raise ValueError("shards")
    if top == "bus" and not combine:
        size = payload if broadcast else payload * n
        return latency + ceil(size, width), size, 0, 0
    depth = [0]
    children = Counter()
    for i in range(1, n + 1):
        p = parent(i, n, top)
        depth.append(depth[p] + 1)
        children[p] += 1
    # One-way ring collection numbers owners by distance to the sink.
    # Only scatter uses unequal shards. Collection always has equal parts.
    load = [0] + list(shards or (payload,) * n)
    cycles = hops = adds = extra = 0
    for level in range(max(depth), 0, -1):
        nodes = [i for i in range(1, n + 1) if depth[i] == level]
        traffic = [payload if broadcast or combine else load[i] for i in nodes]
        cycles += latency + ceil(sum(traffic) if top == "bus" else max(traffic), width)
        hops += sum(traffic)
        receivers = set()
        for i in nodes:
            p = parent(i, n, top)
            receivers.add(p)
            load[p] += load[i]
        if combine:
            fan = [children[p] - int(p == 0) for p in receivers]
            adds += sum(fan)
            cycles += max(fan) * ceil(payload // 4, 128 // n)
            extra += sum(fan) * payload * 2
    if combine and adds != n - 1:
        raise ArithmeticError("reduction")
    return cycles, hops, adds, extra


@lru_cache(None)
def base(k, case):
    rows = stack(k, case)
    # Detailed layer clocks cross-check each distinct tensor format.
    from simulations.layer_engine import plan, layers

    events = Counter()
    memo = {}
    for layer, row in zip(layers(), rows):
        if id(row) not in memo:
            slow = plan(k, case, layer, True)
            if total([slow]) != total([row]):
                raise ArithmeticError("clock mismatch")
            memo[id(row)] = Counter(
                (e["op"].split()[-1], e["link"], layer[e["op"].split()[0]]["shape"][1])
                for e in slow["events"]
                if e["op"].endswith((" distribute", " gather", " reduce"))
            )
        events.update(memo[id(row)])
    return total(rows), events


@lru_cache(None)
def score(key, case, latency=2, divisor=1):
    if len(key) != 11 or set(key) - set("01") or key[10] > key[2] or divisor < 1:
        raise ValueError(key)
    k = key[:8]
    top = TOPO[int(key[8:10], 2)]
    n = 8 if k[5] == "1" else 4
    orig, events = base(k, case)
    result = orig.copy()
    width = case[4] // divisor
    result.update(
        projection_bytes=0, projection_hops=0, reduction_adds=0, projection_service=0
    )
    for (op, size, cols), reps in events.items():
        rows = k[2] == "0"
        broadcast = rows and op == "distribute" and k[6] == "1"
        combine = op == "reduce" and key[-1] == "1"
        part = size if broadcast else size // n
        if not broadcast and size % n:
            raise ArithmeticError("uneven bytes")
        shards = ()
        if not rows and op == "distribute":
            blocks = cols // 256
            full, tail = divmod(blocks, n)
            shards = tuple((full + int(i < tail)) * (size // blocks) for i in range(n))
        duration, hops, adds, extra = route(
            n, top, width, latency, part, broadcast, combine, shards
        )
        old = 4 + ceil(size, case[4])
        if op == "reduce":
            result["reduction_adds"] += reps * (n - 1) * (part // 4)
        if combine:
            old += ceil((n - 1) * (part // 4), 128 // n)
            duration += ceil(extra, 1024)
        result["cycles"] += (duration - old) * reps
        result["link"] += (hops - size) * reps
        result["local"] += extra * reps
        for field, v in zip(
            ("projection_bytes", "projection_hops", "projection_service"),
            (
                size,
                hops,
                duration
                + (
                    ceil((n - 1) * (part // 4), 128 // n)
                    if op == "reduce" and not combine
                    else 0
                ),
            ),
        ):
            result[field] += reps * v
    return result
