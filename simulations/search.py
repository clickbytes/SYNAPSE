"""SPECULATIVE Qwen3-4B design experiment. Python 3.10+, no dependencies.

All technology coefficients below are scenario assumptions, not measured PPA.
One 8 GiB GDDR device, batch one. All families unpack identical Q4_K_M
weights into floating arithmetic with FP32 accumulation and FP16 KV storage.
No numerical emulation, sparsity, quality credit, or physical validation.
"""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

TRAIN = (128, 384, 640, 896, 1152, 1536)
SEEDS = (17, 43, 101)
MIB = 1024**2
KV = 147456
STEPS = 32


class Policy(NamedTuple):
    name: str
    topology: str
    # Fractions of installed MACs useful after mapping/partitioning.
    matrix: float
    vector: float
    # Number of materialized activation round trips per block.
    spills: int
    # Fraction of routed bytes terminating at local consumers.
    local: float
    # Extra area (mm²) and full-load W per cluster at 1 GHz.
    area: float
    power: float
    dispatch_ns: int


# Fixed family-specific mechanisms; speed and area tradeoffs are hypotheses.
POLICY = {
    "A": Policy("SIMD issue", "bus", .34, .50, 8, 0, .35, .28, 180),
    "B": Policy("GPU warp issue", "mesh", .56, .31, 7, .05, .86, .65, 145),
    "C": Policy("Systolic tiles", "mesh", .78, .09, 6, .10, .58, .43, 135),
    "D": Policy("Fused dataflow", "mesh", .65, .34, 2, .15, .95, .74, 65),
    "E": Policy("Memory-side KV reuse", "ring", .39, .50, 4, .25, .92, .68, 105),
    "F": Policy("Distributed SRAM", "mesh", .53, .43, 3, .40, 1.10, .78, 105),
    # Dedicated 3:1 split. Idle resources remain charged in both phases.
    "G": Policy("Separate phase engines", "bus", .80*.75, .70*.25, 4, .15, 1.18, .90, 85),
    "H": Policy("Matrix and vector pools", "mesh", .77*.67, .72*.33, 3, .15, 1.05, .80, 95),
    "I": Policy("Near-memory partitions", "ring", .38, .52, 4, .65, 1.65, 1.15, 110),
    "J": Policy("Hybrid fused tiles", "mesh", .66, .32, 2, .30, 1.45, 1.02, 75),
}
SPACE = {
    "family": tuple(POLICY),
    "clusters": (4, 8, 12, 16, 24, 32),
    "units": (2, 4, 8, 12, 16),            # engines/cluster
    "lanes": (128, 256, 512),              # MACs/engine/cycle
    "mhz": (800, 1000, 1200, 1400),
    "local_kib": (256, 512, 1024, 2048, 4096),  # SRAM/cluster
    "channels": (2, 4, 6, 8),              # device-wide 64 GB/s channels
    "link_bytes": (32, 64, 128, 256),       # aggregate injection/cluster/cycle
}


def describe(g):
    """Cost before scoring. Rejected designs retain the reason in the audit."""
    for k, options in SPACE.items():
        if g[k] not in options:
            raise ValueError(k)
    p = POLICY[g["family"]]
    c, u, f = g["clusters"], g["units"], g["mhz"] / 1000
    s = c * g["local_kib"] / 1024
    macs = c * u * g["lanes"]
    link = c * g["link_bytes"] / 128
    bw = 64 * g["channels"]
    peak = 2 * macs * f / 1000  # TFLOP/s
    # Fixed control, I/O PHYs, cluster controls, engine registers + unpackers,
    # MAC arrays, banked SRAM, routing. External GDDR die area excluded.
    area = (34 + 11*g["channels"] + c*(1.15+p.area) + .11*c*u
            + .00093*macs + .58*s + .63*link)
    # Full-rate envelope. 8 pJ/bit GDDR incl PHY, .28 pJ/FLOP,
    # .8 pJ/routed byte, 1.2 pJ/SRAM byte at 256 B/cycle/cluster.
    power = (19 + .064*bw + .28*peak + .035*s
             + f*(c*(.65+p.power) + .055*c*u + .0008*link*128
                  + .0012*256*c))
    # Model + KV + context-independent 1 GiB workspace + SRAM backing.
    capacity = 2497280256 + KV*2048 + 1024**3 + s*MIB
    g = {k: g[k] for k in SPACE}
    key = hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()[:20]
    reasons = [reason for reason, invalid in (
        ("area", area > 400), ("power", power > 250), ("memory", capacity > 8*1024**3),
        ("scratch", (g["local_kib"]/2 - u*16)*c < 16),
        ("partition", g["family"] == "I" and c % g["channels"] != 0),
    ) if invalid]
    return dict(g, id=key, name=p.name, topology=p.topology, area=area,
                power=power, peak_tflops=peak, bandwidth=bw, sram_mib=s,
                classification="SPECULATIVE", invalid=",".join(reasons))


def pipeline(stages, tiles):
    """Finish time of equal tiles through serial queues with TWO live slots.

    One tile takes sum(stages)/tiles. Each later completion is bounded by
    the previous completion + bottleneck service or by completion two back
    + one full path (slot release). Closed form of that max-plus recurrence.
    Every block has a barrier. No inter-block or inter-token overlap.
    """
    path, bottleneck = sum(stages)/tiles, max(stages)/tiles
    pairs, tail = divmod(tiles-1, 2)
    return path + pairs*max(2*bottleneck, path) + tail*bottleneck


def predict(genome, context, factor=1, *, queue=True, bandwidth=None, routing=1, unpack=1, measured_layout=False, stall_ns=0, compute_factor=1):
    """Return (prefill ms, 32-step teacher-forced decode ms).

    Factor scales attained rates only, with explicit nameplate ceilings.
    One half of SRAM holds two streaming buffers. The rest holds per-engine
    scratch and a query tile. No assumption of persistent weight residency.
    """
    if not 1 <= context <= 2048-STEPS or factor <= 0 or not math.isfinite(factor):
        raise ValueError("invalid workload or rate factor")
    g = describe(genome)
    if g["invalid"]:
        raise ValueError(g["invalid"])
    p = POLICY[g["family"]]
    c, f = g["clusters"], g["mhz"]/1000
    # Effective service capacities in bytes or FLOPs per millisecond.
    dram = (g["bandwidth"] if bandwidth is None else bandwidth) * min(1, .77*factor) * 1e6
    hops = {"bus": 1, "ring": max(1, c/4), "mesh": math.sqrt(c)*2/3}[p.topology]
    ports = min(c, 4) if p.topology == "bus" else c
    fabric = ports*g["link_bytes"]*f*min(1, .75*factor)*1e6
    sram = c*256*f*min(1, .80*factor)*1e6
    tile = g["sram_mib"] * MIB / 4
    scratch = 16384*c*g["units"]
    queries = min(128, int((2*tile - scratch)//(2*4096*2)))
    # Reserve one query by rejecting zero query capacity at legality check.
    if queries < 1:
        raise ValueError("insufficient attention scratch")
    barrier = (p.dispatch_ns + hops*4/f + 80 + stall_ns)*1e-6

    def operation(weights, kv, activations, flops, utilization):
        external = weights + kv + activations
        # Two unpack operations per weight, approx. 1.6 weights per byte.
        compute = (flops + unpack*3.2*weights)/(g["peak_tflops"]*min(1, utilization*factor*compute_factor)*1e9)
        route = external * (1-p.local)*hops * routing / fabric
        # Local reads + writes and expanded weight delivery share compute time.
        local = (2*external + 3.2*weights)/sram
        stages = (external/dram, route, max(local, compute))
        return barrier + (pipeline(stages, math.ceil(external/tile)) if queue else max(stages))

    def body(count, past, utilization):
        # KV write plus reads per causal query tile. Each tile reads all
        # keys through its right edge. Each body layer has identical demand.
        blocks = math.ceil(count/queries)
        keys = blocks*past + queries*(blocks-1)*blocks/2 + count
        attention = count*past + count*(count+1)/2
        return 36*operation((2172248064 if measured_layout else 2250000000)/36, KV*(count+keys)/36,
                            count*2560*2*2*p.spills,
                            ((7266631680 if measured_layout else 7.2e9)*count + 589824*attention)/36, utilization)

    head = operation(319075840 if measured_layout else 240000000, 0, 151936*4, 777912320 if measured_layout else .78e9, p.vector)
    prefill = head + sum(body(min(512, context-i), i, p.matrix)
                         for i in range(0, context, 512))
    decode = STEPS*head + sum(body(1, context+i, p.vector) for i in range(STEPS))
    return prefill, decode


ANCHOR = describe(dict(family="A", clusters=16, units=8, lanes=256, mhz=1000,
                       local_kib=1024, channels=8, link_bytes=128))


def score(g, reference, factor=1, queue=False):
    # Per-token divisors cancel within each matched phase/context ratio.
    return max(t/base for n, pair in reference.items()
               for t, base in zip(predict(g, n, factor, queue=queue), pair))


def proposal(rng, elite):
    if not elite or rng.random() < .15:
        return {k: rng.choice(v) for k, v in SPACE.items()}
    a, b = rng.sample(elite, 2)
    child = {k: rng.choice((a[k], b[k])) for k in SPACE}
    for k in rng.sample(list(SPACE), rng.choice((1, 1, 2, 3))):
        child[k] = rng.choice([v for v in SPACE[k] if v != child[k]])
    return child


def optimize(method, seed, reference, population, rejected):
    start = time.perf_counter()
    rng = random.Random(seed)
    elite, order, history = [], {}, []
    duplicates = invalid = 0
    for generation in range(10):
        batch = []
        while len(batch) < 50:
            row = describe(proposal(rng, elite))
            key = row["id"]
            if row["invalid"]:
                rejected.append(dict(row, method=method, seed=seed, generation=generation))
                invalid += 1
                continue
            if key in order:
                duplicates += 1
                continue
            # Recompute even if another run saw this candidate.
            row["score"] = score(row, reference)
            row["low_rate_score"] = score(row, reference, .70)
            row["high_rate_score"] = score(row, reference, 1.15)
            population[key] = row
            order[key] = row["score"]
            batch.append(row)
            if len(order) % 25 == 0:
                history.append(min(order.values()))
        if method == "evolution":
            # Elitism plus one survivor from each represented family.
            ranked = sorted(elite+batch, key=lambda x: (x["score"], x["id"]))
            by_family = {}
            for row in ranked:
                by_family.setdefault(row["family"], row)
            elite = list(by_family.values())
            elite += [r for r in ranked if r not in elite][:20-len(elite)]
    return dict(method=method, seed=seed, evaluations=len(order), rejected=invalid,
                duplicates=duplicates, seconds=time.perf_counter()-start, best=history[-1],
                history=history, ids=list(order))


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    base = {n: predict(ANCHOR, n, queue=False) for n in TRAIN}
    detailed = {n: predict(ANCHOR, n) for n in TRAIN}
    population, rejected = {}, []
    runs = [optimize(method, seed, base, population, rejected)
            for seed in SEEDS for method in ("random", "evolution")]
    rows = sorted(population.values(), key=lambda r: (r["score"], r["area"], r["power"], r["id"]))
    if len(rows) < 1000 or {r["family"] for r in rows} != set(POLICY):
        raise RuntimeError("population coverage failed")
    frontier = []
    for row in rows:
        row["pareto"] = not any(
            a["area"] <= row["area"] and a["power"] <= row["power"]
            and (a["score"], a["area"], a["power"]) != (row["score"], row["area"], row["power"])
            for a in frontier)
        if row["pareto"]:
            frontier.append(row)
    sample = rows[:30] + random.Random(883).sample(rows[30:], 30)
    for index, row in enumerate(sample):
        row["screen"] = "top" if index < 30 else "audit"
        row["queue_score"] = score(row, detailed, queue=True)
        row["pessimistic"] = score(row, detailed, .70, queue=True)
        row["optimistic"] = score(row, detailed, 1.15, queue=True)
    best = min(sample, key=lambda r: (r["pessimistic"], r["power"], r["area"], r["id"]))
    report = dict(classification="SPECULATIVE", runs=runs, anchor=ANCHOR,
                  contexts=TRAIN, audit_seed=883, rate_factors=[.70, 1, 1.15],
                  top_min=min(r["pessimistic"] for r in sample[:30]),
                  audit_min=min(r["pessimistic"] for r in sample[30:]),
                  history_interval=25, frontier_size=len(frontier))
    for name, value in (("population", rows), ("rejected", rejected),
                        ("best", best), ("optimization", report)):
        (output / (name+".json")).write_text(
            json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n",
            encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
