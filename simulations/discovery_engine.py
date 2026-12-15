"""Discrete-event comparison of alternative layer-zero data placements."""

from dataclasses import dataclass, asdict
from itertools import product
from heapq import heappop, heappush
from pathlib import Path
from collections import Counter
import json

ROOT = Path("experiments/discovery")


@dataclass(frozen=True)
class Genome:
    near_kv: bool = False
    near_weights: bool = False
    columns: bool = False
    stream: bool = False
    threads: bool = False
    reuse: bool = False

    def __post_init__(self):
        if (
            not all(type(v) is bool for v in vars(self).values())
            or (self.stream and not self.columns)
            or (self.reuse and not self.threads)
        ):
            raise ValueError("illegal topology")


FAMILIES = dict(
    P1=Genome(),
    P2=Genome(near_weights=True),
    P3=Genome(columns=True),
    P4=Genome(threads=True, reuse=True),
    P5=Genome(columns=True, stream=True),
    P6=Genome(near_kv=True),
    P7=Genome(True, True, True, True, True, True),
)


def space():
    return [
        Genome(*bits)
        for bits in product((False, True), repeat=6)
        if (not bits[3] or bits[2]) and (not bits[5] or bits[4])
    ]


def scenarios():
    return product((4, 256, 4096), (1, 4), (32, 128))


@dataclass(frozen=True)
class Resources:
    owners: int = 8
    lanes: int = 128
    backing_width: int = 32
    scratch_width: int = 256
    scratch: int = 512 * 1024
    capacity: int = 64 * 1024 * 1024
    descriptor: int = 16
    state: int = 256
    start: int = 4
    chunk: int = 128
    fallback: int = 16
    code: int = 4096


HW = Resources()


def ceil(n, d):
    return (n + d - 1) // d


class Schedule:
    """Issue a dependency-ready operation to its single-server resource."""

    def __init__(self, width, hw):
        self.widths = dict(
            backing=hw.backing_width,
            local=hw.scratch_width,
            link=width,
            control=hw.descriptor,
        )
        self.hw = hw
        self.nodes = []
        self.edges = []
        self.degree = []
        self.bytes = Counter()
        self.macs = 0

    def add(self, deps, op, unit, n=0, cycles=0, macs=0):
        kind = unit.split(".")[0]
        if n:
            self.bytes[kind] += n
            cycles = self.hw.start + ceil(n, self.widths[kind])
        if cycles <= 0:
            raise ValueError(op)
        self.macs += macs
        i = len(self.nodes)
        self.nodes.append((op, unit, n, cycles))
        self.edges.append([])
        parents = set(k for k in deps if k is not None)
        self.degree.append(len(parents))
        for k in parents:
            self.edges[k].append(i)
        return i

    def execute(self, full):
        ready = []
        release = [0] * len(self.nodes)
        for i, k in enumerate(self.degree):
            if k == 0:
                heappush(ready, (0, i))
        free = Counter()
        busy = Counter()
        events = []
        waiting = seen = 0
        while ready:
            t, i = heappop(ready)
            op, unit, n, duration = self.nodes[i]
            start = max(t, free[unit])
            end = start + duration
            free[unit] = end
            busy[unit] += duration
            waiting += start - t
            seen += 1
            if full:
                events.append(dict(op=op, unit=unit, start=start, end=end, bytes=n))
            for child in self.edges[i]:
                release[child] = max(release[child], end)
                self.degree[child] -= 1
                if not self.degree[child]:
                    heappush(ready, (release[child], child))
        if seen != len(self.nodes):
            raise ArithmeticError("dependency cycle")
        cycles = max(free.values())
        if full:
            events.sort(key=lambda e: e["start"])
        return dict(
            cycles=cycles,
            **self.bytes,
            macs=self.macs,
            wait_sum=waiting,
            operations=seen,
            utilization=self.macs / (cycles * self.hw.lanes * self.hw.owners),
            link_busy=busy["link"] / cycles,
            events=events,
        )


def simulate(genome, context, requests, link_width, *, full=False, hw=HW):
    g = genome
    if (
        hw.owners != 8
        or min(
            context,
            requests,
            link_width,
            hw.backing_width,
            hw.scratch_width,
            hw.chunk,
            hw.descriptor,
            hw.state,
            hw.start,
        )
        <= 0
        or hw.lanes < 2
        or hw.lanes % 2
    ):
        raise ValueError("geometry")
    active = min(4, requests) if g.threads else 1
    # Reserve distinct KV and weight slots plus private vector and reduction space.
    scratch = (
        hw.chunk * 1024
        + 64 * 2304
        + active * (16384 + 10240 * 2 + 4096 + hw.state)
        + 4096
    )
    # At reduction the KV/weight slots can be reclaimed after the join.
    if g.columns:
        scratch = max(scratch, active * (9 * 10240 + hw.state) + 4096)
    else:
        scratch += active * 16384
    hybrid = g.near_kv and g.near_weights
    if hw.fallback <= 0 or hw.fallback >= hw.lanes or hw.fallback % 2 or hw.code <= 0:
        raise ValueError("fallback")
    if hybrid:
        scratch += hw.code
    capacity = 320 * 2304 + requests * context * 1024
    if scratch > hw.scratch or capacity > hw.capacity:
        raise ValueError("capacity")
    s = Schedule(link_width, hw)
    add = s.add
    lanes = (hw.lanes - hw.fallback * hybrid) // (
        2 if g.stream or g.near_kv != g.near_weights else 1
    )

    def command(deps, op, count=1):
        return add(deps, op, "control", count * hw.descriptor)

    def route(dep, op, n):
        return add([dep], op, "link", n)

    def unit(kind, i):
        return f"{kind}.{i}"

    def execute(dep, i, near, op, macs, other):
        return add(
            [dep],
            op,
            unit(
                ("memoryALU" if near else "centralALU")
                + (
                    (".attention" if op == "grouped attention" else ".projection")
                    if g.stream
                    else ""
                ),
                i,
            ),
            cycles=ceil(macs + other, lanes),
            macs=macs,
        )

    fence = None
    for base in range(0, requests, active):
        batch = min(active, requests - base)
        entry = add(
            [fence],
            "allocate contexts" if g.threads else "dispatch",
            "control",
            batch * (hw.state if g.threads else hw.descriptor),
        )
        heads = []
        for i in range(8):
            local = unit("local", i)
            mem = unit("backing", i)
            dep = entry
            for _ in range(batch):
                dep = command([dep], "wake KV owner" if g.threads else "KV command")
                dep = route(dep, "KV append", 1024)
                dep = add([dep], "KV write", mem, 1024)
                if g.near_kv:
                    dep = route(dep, "query", 2048)
                dep = add([dep], "stage query", local, 2048)
                for pos in range(0, context, hw.chunk):
                    count = min(hw.chunk, context - pos)
                    n = count * 1024
                    dep = command([dep], "KV chunk")
                    dep = add([dep], "KV read", mem, n)
                    if not g.near_kv:
                        dep = route(dep, "KV to processor", n)
                    dep = add([dep], "KV stage and read", local, 2 * n)
                    dep = execute(
                        dep,
                        i,
                        g.near_kv,
                        "grouped attention",
                        1024 * count,
                        4 * count * 8,
                    )
                dep = add([dep], "attention vector", local, 2048)
                # With column ownership, a head group is consumed at its owner.
                if g.columns:
                    if g.near_kv != g.near_weights:
                        dep = add([dep], "head read", local, 2048)
                        dep = route(dep, "move head group", 2048)
                        dep = add([dep], "head store", local, 2048)
                else:
                    dep = add([dep], "head read", local, 2048)
                    dep = route(dep, "gather head group", 2048)
                    dep = add([dep], "gather store", "local.0", 2048)
            heads.append(dep)
        barrier = None if g.stream else command(heads, "head barrier", 8)
        done = []
        for i in range(8):
            local = unit("local", i)
            dep = heads[i] if g.stream else barrier
            if not g.columns:
                dep = add([dep], "gather read", "local.0", batch * 16384)
                dep = route(dep, "replicate activation", batch * 16384)
                dep = add([dep], "stage activation", local, batch * 16384)
            width = 512 if g.columns else 4096
            rows = 2560 if g.columns else 320
            for _ in range(1 if g.reuse else batch):
                users = batch if g.reuse else 1
                for _ in range(rows // 64):
                    coeff = 64 * width
                    n = coeff * 144 // 256
                    dep = command(
                        [dep],
                        "wake tile" if g.threads else "projection tile",
                        users if g.threads else 1,
                    )
                    dep = add([dep], "weight read", unit("backing", i), n)
                    if not g.near_weights:
                        dep = route(dep, "weight transfer", n)
                    dep = add([dep], "weight stage and read", local, 2 * n)
                    dep = add([dep], "activation read", local, users * width * 4)
                    dep = execute(
                        dep,
                        i,
                        g.near_weights,
                        "unpack and project",
                        users * coeff,
                        coeff,
                    )
                    dep = add([dep], "write results", local, users * 64 * 4)
            done.append(dep)
        barrier = command(done, "reclaim projection slots", 8) if g.columns else None
        transfers = []
        for i, ready in enumerate(done):
            dep = add(
                [ready, barrier], "read results", unit("local", i), batch * rows * 4
            )
            dep = route(
                dep, "partial sums" if g.columns else "output rows", batch * rows * 4
            )
            transfers.append(dep)
        fence = command(transfers, "join", 8)
        if g.columns:
            # One designated owner reduces the eight partial vectors in order.
            fence = add(
                [fence], "partial stage and read", "local.0", batch * 8 * 10240 * 2
            )
            fence = execute(fence, 0, g.near_weights, "reduce", 0, batch * 7 * 2560)
            fence = add([fence], "final write", "local.0", batch * 10240)
            fence = route(fence, "final output", batch * 10240)
        if g.threads:
            fence = add([fence], "retire contexts", "control", batch * hw.state)
    result = s.execute(full)
    if result["macs"] != requests * (8192 * context + 2560 * 4096):
        raise ArithmeticError("useful work")
    return dict(
        context=context,
        requests=requests,
        link_width=link_width,
        scratch_per_owner=scratch,
        backing_per_owner=capacity,
        **result,
    )


def comparison():
    rows = []
    for args in scenarios():
        group = []
        for family, g in FAMILIES.items():
            row = simulate(g, *args, full=True)
            events = row["events"]
            start = next(i for i, e in enumerate(events) if e["op"] == "weight read")
            row["events"] = events[:8] + events[start : start + 8] + events[-8:]
            group.append(dict(family=family, **row))
        for x in group:
            axes = ("cycles", "backing", "link")
            x["pareto"] = not any(
                all(y[k] <= x[k] for k in axes) and any(y[k] < x[k] for k in axes)
                for y in group
            )
        rows += group
    return dict(rows=rows)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "genome.json").write_text(
        json.dumps(
            dict(
                resources=asdict(HW),
                families={k: asdict(v) for k, v in FAMILIES.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    (ROOT / "comparison.json").write_text(json.dumps(comparison(), indent=2) + "\n")
