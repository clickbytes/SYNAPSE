"""Projection fanout sensitivity with an unchanged 36-layer compute schedule."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
from simulations.layer_engine import ceil
from simulations.route_engine import base, score, FINAL as HISTORICAL

ROOT = Path("experiments/fanout")
PAIR = (("prefill", 0, 40, 1, 64, 4), ("decode", 1535, 1, 3, 128, 4))
SETUP = 2


@lru_cache(None)
def geometry(n):
    if type(n) is not int or n not in (4, 8):
        raise ValueError("four or eight owners")
    depth = [0]
    subtree = [1] * (n + 1)
    for i in range(1, n + 1):
        depth.append(depth[(i - 1) // 2] + 1)
    for i in range(n, 0, -1):
        subtree[(i - 1) // 2] += subtree[i]
    levels = tuple(
        max(subtree[i] for i, d in enumerate(depth) if d == level)
        for level in range(1, max(depth) + 1)
    )
    return levels, sum(depth)


def service(mode, n, width, group, broadcast, packet):
    """Bytes per packet: one multicast source or one shard per gather source."""
    levels, path_sum = geometry(n)
    if (
        any(type(x) is not int or x <= 0 for x in (width, group, packet))
        or group > n
        or type(broadcast) is not bool
    ):
        raise ValueError("invalid transfer")
    beats = ceil(packet, width)
    if mode == "bus":
        grants = ceil(n, group) if broadcast else n
        return grants * (SETUP + beats), grants * packet, grants * beats, 0
    if mode not in ("rounds", "pipeline") or group != n:
        raise ValueError("tree uses native replication")
    if mode == "rounds":
        cycles = sum(SETUP + (1 if broadcast else size) * beats for size in levels)
        # Conservative dedicated capacity on every attached path at a router.
        reservation = max(1, levels[0] if not broadcast else 1) * beats * width
    else:
        # All gather sources start concurrently. After sending its own packet
        # each parent can issue one child beat per cycle without an empty slot.
        cycles = (
            (SETUP + 1) * len(levels) + beats - 1
            if broadcast
            else SETUP + levels[0] * beats
        )
        reservation = 3 * width
    traversals = n if broadcast else path_sum
    return cycles, traversals * packet, traversals * beats, reservation


def genome(n):
    geometry(n)
    return "11011" + str(int(n == 8)) + "11"


def schedule(n, case, mode, group, regime):
    if regime not in ("link", "aggregate", "root"):
        raise ValueError("regime")
    original, events = base(genome(n), case)
    width = case[4]
    if mode != "bus" and regime != "link":
        divisor = n if regime == "aggregate" else 2
        if width % divisor:
            raise ValueError("uneven links")
        width //= divisor
    values = Counter()
    reserve = 0
    for (op, size, _), count in events.items():
        b = op == "distribute"
        if not b and (op != "gather" or size % n):
            raise ValueError("row schedule only")
        packet = size if b else size // n
        if packet % width and case not in HISTORICAL:
            raise ValueError("unaligned workload")
        cycles, hops, beats, fifo = service(mode, n, width, group, b, packet)
        reserve = max(reserve, fifo)
        values["base_service"] += count * (4 + ceil(size, case[4]))
        values["base_bytes"] += count * size
        values["multicast" if b else "gather"] += count * cycles
        values["hops"] += count * hops
        values["beats"] += count * beats
        values["packets"] += count
        values["sink_bytes"] += count * (size * n if b else size)
        if b:
            values["source_bytes"] += count * size
    fixed = original["cycles"] - values["base_service"]
    bus = mode == "bus"
    if fixed <= 0 or original["scratch"] + 3 * reserve > 32 * 1024**2 // n:
        raise ValueError("resource envelope")
    return dict(
        **values,
        fixed=fixed,
        cycles=fixed + values["multicast"] + values["gather"],
        width=width,
        installed=width * (1 if bus else n),
        fifo_bytes=n * reserve,
        scratch_per_owner=original["scratch"],
        backing=original["backing"],
        macs=original["macs"],
        other_link=original["link"] - values["base_bytes"],
    )


def combine(rows):
    return {
        f: sum(row[f] for row in rows)
        for f in (
            "cycles",
            "fixed",
            "beats",
            "hops",
            "multicast",
            "gather",
            "macs",
            "backing",
            "sink_bytes",
        )
    }


def compare(n, regime, cases=PAIR):
    scenarios = {
        **{f"bus-{g}": ("bus", g) for g in range(1, n + 1)},
        "rounds": ("rounds", n),
        "pipeline": ("pipeline", n),
    }
    data = {}
    for name, (mode, group) in scenarios.items():
        phases = [schedule(n, c, mode, group, regime) for c in cases]
        data[name] = dict(phases=phases, total=combine(phases))
    reference = data[f"bus-{n}"]["total"]
    bounds = {}
    for name in ("rounds", "pipeline"):
        tree = data[name]["total"]
        for field in ("fixed", "backing", "macs", "sink_bytes"):
            if tree[field] != reference[field]:
                raise ArithmeticError(field)
        limit = tree["cycles"]
        capacity = next(
            (g for g in range(1, n + 1) if data[f"bus-{g}"]["total"]["cycles"] < limit),
            None,
        )
        # Bus derating multiplies beat time on both distribute and gather.
        # Startup stays fixed. At equality the two organizations tie.
        ratio = 1 + Fraction(limit - reference["cycles"], reference["beats"])
        bounds[name] = dict(
            first_strict_bus_capacity=capacity,
            tie_beat_time=str(ratio),
            tie_hop_price=str(Fraction(tree["hops"], reference["hops"])),
            bus_two_minus_tree=data["bus-2"]["total"]["cycles"] - limit,
            bus_derating={
                str(x): reference["cycles"] + (x - 1) * reference["beats"] - limit
                for x in (1, 2, 3, 4, 8)
            },
        )
    return dict(owners=n, regime=regime, designs=data, bounds=bounds)


def historical():
    checks = []
    for case in HISTORICAL:
        for n in (4, 8):
            for mode, suffix in (("rounds", "100"), ("bus", "000")):
                new = schedule(n, case, mode, n, "link")
                old = score(genome(n) + suffix, case)
                grants = new["packets"] // 2 * (n - 1) * SETUP if mode == "bus" else 0
                # Old service packs shard tails across adjacent senders.
                widths = (n,) if mode == "bus" else geometry(n)[0]
                padding = 0
                for (op, size, _), count in base(genome(n), case)[1].items():
                    if op == "gather":
                        shard = size // n
                        padding += count * sum(
                            q * ceil(shard, case[4]) - ceil(shard * q, case[4])
                            for q in widths
                        )
                if (
                    new["cycles"] != old["cycles"] + grants + padding
                    or new["hops"] != old["projection_hops"]
                ):
                    raise ArithmeticError("historical projection mismatch")
                checks.append(
                    dict(
                        case=case,
                        owners=n,
                        mode=mode,
                        old=old["cycles"],
                        new=new["cycles"],
                        grant_delta=grants,
                        padding_delta=padding,
                    )
                )
    return checks


def run():
    return dict(
        cases=PAIR,
        controls=historical(),
        comparisons=[compare(n, r) for n in (4, 8) for r in ("link", "aggregate")],
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
