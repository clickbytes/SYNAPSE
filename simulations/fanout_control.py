"""Independent paths and per-beat checks for the two service fixtures."""

from collections import Counter
import hashlib
import json
from functools import lru_cache

from simulations.beat_replay import replay
from simulations.fanout import PAIR, ROOT, compare, genome, run
from simulations.route_engine import base


def serialized(n, width, broadcast, packets):
    """Send complete queued messages one depth at a time with a barrier."""
    current = (
        {i: {i: packets[i - 1]} for i in range(1, n + 1)}
        if not broadcast
        else {0: {0: packets[0]}}
    )
    edges = [((i - 1) // 2, i) for i in range(1, n + 1)]
    rounds = []
    frontier = {0}
    while edges:
        batch = [link for link in edges if link[0] in frontier]
        if not batch:
            raise ValueError("unreachable")
        frontier = {v for u, v in batch}
        rounds.append(batch)
        edges = [e for e in edges if e not in batch]
    cycles = hops = toggles = 0
    for links in rounds if broadcast else reversed(rounds):
        slowest = 0
        for parent, node in links:
            src, dst = (parent, node) if broadcast else (node, parent)
            message = current[src]
            previous = 0
            elapsed = 2
            current.setdefault(dst, {})
            for sender, data in message.items():
                if len(data) % width:
                    raise ValueError("partial beat")
                if sender in current[dst]:
                    raise ArithmeticError("duplicate")
                current[dst][sender] = data
                for pos in range(0, len(data), width):
                    beat = int.from_bytes(data[pos : pos + width], "little")
                    toggles += (beat ^ previous).bit_count()
                    previous = beat
                    elapsed += 1
                    hops += width
            slowest = max(slowest, elapsed)
        cycles += slowest
    if broadcast:
        if any(current[i] != {0: packets[0]} for i in range(1, n + 1)):
            raise ArithmeticError("multicast")
    elif current[0] != {i: p for i, p in enumerate(packets, 1)}:
        raise ArithmeticError("gather")
    return dict(cycles=cycles, byte_hops=hops, toggles=toggles)


@lru_cache(None)
def fixture(n, width, group, broadcast, packet, mode):
    packets = [
        hashlib.shake_256(f"synapse/{n}/{broadcast}/{i}/{packet}".encode()).digest(
            packet
        )
        for i in range(1 if broadcast else n)
    ]
    if mode == "rounds":
        return serialized(n, width, broadcast, packets)
    return replay(
        "bus" if mode == "bus" else "tree", n, width, group, broadcast, packets
    )


def check(row):
    n = row["owners"]
    results = {}
    for name, item in row["designs"].items():
        mode = name.split("-")[0]
        g = int(name.split("-")[1]) if mode == "bus" else n
        phases = []
        for case, expected in zip(PAIR, item["phases"], strict=True):
            width = expected["width"]
            tot = Counter()
            peak = 0
            for (op, size, _), count in base(genome(n), case)[1].items():
                b = op == "distribute"
                length = size if b else size // n
                values = fixture(n, width, g if b else n, b, length, mode)
                tot["multicast" if b else "gather"] += values["cycles"] * count
                tot["hops"] += values["byte_hops"] * count
                tot["synthetic_toggles"] += values["toggles"] * count
                peak = max(peak, values.get("peak_buffer", 0))
            if any(expected[k] != tot[k] for k in ("multicast", "gather", "hops")):
                raise ArithmeticError((name, case, tot))
            if peak > expected["fifo_bytes"]:
                raise ArithmeticError("FIFO overflow")
            phases.append(
                dict(**tot, peak_pipeline_bytes=peak if mode == "pipeline" else None)
            )
        results[name] = phases
    return dict(regime=row["regime"], owners=n, results=results)


def study():
    fixtures = run()
    if json.loads(json.dumps(fixtures)) != json.loads(
        (ROOT / "model.json").read_text()
    ):
        raise ArithmeticError("archive")
    control = [compare(n, "root") for n in (4, 8)]
    all_rows = fixtures["comparisons"] + control
    return dict(root=control, replay=[check(row) for row in all_rows])


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
