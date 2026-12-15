"""P1 FP32 attention kernel only. Uncalibrated stage service in cycles."""

import json
from itertools import product
from simulations.residency import ROOT, KV


def ceil(n, d):
    return (n + d - 1) // d


def simulate(n, link, backing, near_lanes=0, pipeline=False, trace=None):
    if (
        any(type(x) is not int or x <= 0 for x in (n, link, backing))
        or type(near_lanes) is not int
        or near_lanes < 0
    ):
        raise ValueError("invalid service parameters")
    lanes = near_lanes or 128

    def move(size, rate):
        return 12 + ceil(size, rate)

    query = 4096 * 4
    setup = 32 + move(KV, link) + move(KV, backing) + ceil(query, 128)
    finish = ceil(query, 128)
    if near_lanes:
        setup += move(query, link)
        finish += move(query, link)
    slots = [setup] * (2 if pipeline else 1)
    memory = wire = stage = compute = setup
    for i, start in enumerate(range(0, n, 4)):
        count = min(n - start, 4)
        size = count * KV
        slot = i % len(slots)
        begin = max(slots[slot], memory)
        memory = begin + move(size, backing)
        link_start = max(wire, memory) if not near_lanes else memory
        wire = link_start + (0 if near_lanes else move(size, link))
        stage_start = max(stage, wire)
        stage = stage_start + 2 * ceil(size, 128)
        compute_start = max(stage, compute)
        compute = compute_start + ceil(count * 32 * 384, lanes) + ceil(count * 64, 8)
        slots[slot] = compute
        if trace is not None:
            trace.append(
                (
                    slot,
                    size,
                    begin,
                    memory,
                    link_start,
                    wire,
                    stage_start,
                    stage,
                    compute_start,
                    compute,
                )
            )
    return compute + finish


def run():
    data = json.loads((ROOT / "memory-side.json").read_text())
    lengths = sorted({r["positions"] for r in data if not r["real"]})
    for n, link, backing, pipeline in product(
        lengths, (16, 32, 64), (32, 128), (False, True)
    ):
        central = simulate(n, link, backing, 0, pipeline)
        remote = [
            simulate(n, link, backing, lanes, pipeline) for lanes in (32, 64, 96, 128)
        ]
        yield dict(
            n=n,
            link=link,
            backing=backing,
            pipeline=pipeline,
            central=central,
            nearby=remote,
        )


if __name__ == "__main__":
    print(json.dumps(list(run()), indent=2))
