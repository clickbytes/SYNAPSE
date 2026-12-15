"""P1 multi-workload screen. Never mix cost estimates from different genomes."""

from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

from simulations.dispatch import COST
from simulations.p1_groups import load
from simulations.p1_timing import Hardware, BankPolicy, ceil, tiles, matrix_cycles

SPACE = (
    (1, 2),
    (False, True),
    (False, True),
    (4, 8, 16, 32, 64),
    (1, 2, 3),
    (False, True),
)
OBJECTIVES = ("request", "first", "last", "external", "allocated", "ports")


@dataclass(frozen=True)
class Genome:
    slots: int
    shared: bool
    early: bool
    rows: int
    contexts: int
    resident: bool

    def __post_init__(self):
        if any(
            type(x) is not type(domain[0]) or x not in domain
            for x, domain in zip(asdict(self).values(), SPACE, strict=True)
        ):
            raise ValueError("unsupported gene")


class Screen:
    def __init__(self):
        stream, events, report = load()
        self.storage = report["storage"]
        self.history = sum(k for _, _, op, *_, k in stream if op == "KV_WRITE")
        self.base = [[Counter() for _ in range(4)] for _ in range(2)]
        shapes = [Counter() for _ in range(4)]
        h = Hardware()
        regs = {}
        for row, event in zip(stream, events, strict=True):
            pos, pc, op, d, a, b, w, n, k = row
            if op == "MATVEC":
                shapes[pos][n, regs[a], w // n] += 1
            else:
                for resident in (False, True):
                    t = self.base[resident][pos]
                    cycles = event[4] - event[3]
                    if resident and op == "KV_WRITE":
                        cycles = 1 + ceil(2 * k, h.local)
                    if resident and op == "ATTENTION":
                        cycles -= h.latency + ceil(k, h.bus)
                    t["cycles"] += cycles
                    t["bytes"] += w + (0 if resident else k)
            if n:
                regs[d] = n
        if not all(s == shapes[0] for s in shapes):
            raise ValueError("shape drift")
        self.shapes = shapes[0]
        self.matrix_bytes = sum(
            n * stride * count for (n, width, stride), count in self.shapes.items()
        )
        self.projections = lru_cache(None)(self._projections)

    def _projections(self, h, policy, lanes, explicit):
        total = 0
        for (n, width, stride), count in self.shapes.items():
            if explicit:
                for *_, duration in tiles(n, width, stride, h, policy, lanes=lanes):
                    pass
            else:
                duration = matrix_cycles(n, width, stride, h, policy, lanes=lanes)
            total += count * (duration + lanes * (1 + ceil(4 * width, h.local)))
        return total

    def evaluate(self, g, explicit=False):
        h = Hardware(buffers=g.slots, rows=g.rows)
        policy = BankPolicy(g.shared, g.early)
        s = self.storage
        allocated = (
            (s["vectors"] // 3 + s["decoded"]) * g.contexts
            + s["packed"] * g.rows * (g.slots + 1)
            + s["decoded"]
            + s["gain"]
            + s["kv"]
            + s["scores"]
            + self.history * g.resident
        )
        if allocated > h.capacity:
            return dict(overflow=allocated - h.capacity)
        base = self.base[g.resident]

        def mat(lanes):
            return self.projections(h, policy, lanes, explicit)

        single = mat(1)
        prefill = sum(t["cycles"] for t in base[:3]) + (
            mat(3) if g.contexts == 3 else 3 * single
        )
        decode = base[3]["cycles"] + single
        paired = g.contexts >= 2
        last = 2 * base[1]["cycles"] + (mat(2) if paired else 2 * single)
        first = last if paired else last // 2
        request_bytes = sum(t["bytes"] for t in base) + self.matrix_bytes * (
            2 if g.contexts == 3 else 4
        )
        pair_bytes = 2 * base[1]["bytes"] + self.matrix_bytes * (1 if paired else 2)
        return dict(
            request=prefill + decode,
            first=first,
            last=last,
            external=request_bytes + pair_bytes,
            allocated=allocated,
            ports=1 if g.shared else g.slots,
            prefill=prefill,
            decode=decode,
            request_bytes=request_bytes,
            pair_bytes=pair_bytes,
        )


def objectives(row):
    return tuple(row[k] for k in OBJECTIVES)


def pareto(points):
    values = {objectives(v) for v in points if "overflow" not in v}
    return {
        p
        for p in values
        if not any(q != p and all(x <= y for x, y in zip(q, p)) for q in values)
    }


def controls(screen):
    ref = json.loads(
        (
            Path(__file__).resolve().parents[1] / "experiments/phase2/reuse/timing.json"
        ).read_text()
    )
    for case in ref:
        g = Genome(2, False, False, 16, 3 if case["grouped"] else 1, case["resident"])
        v = screen.evaluate(g)
        if (v["prefill"], v["decode"], v["allocated"], v["request_bytes"]) != (
            case["prompt"]["cycles"],
            case["feedback"]["cycles"],
            sum(case["allocation"].values()),
            case["prompt"]["external"] + case["feedback"]["external"],
        ):
            raise ValueError("C-0086 drift")
        if not g.resident:
            if v["last"] != (
                COST["lockstep_cycles_per_pair"]
                if case["grouped"]
                else 2 * COST["serial_cycles_per_request"]
            ):
                raise ValueError("C-0087 drift")
    pair = screen.evaluate(Genome(2, False, False, 16, 2, False))
    if (
        pair["allocated"] != COST["local_capacity_used"]
        or pair["pair_bytes"] != COST["lockstep_feedback_bytes"] + 2 * 884736
    ):
        raise ValueError("context accounting")


def run():
    screen = Screen()
    controls(screen)
    rows = [
        dict(genes=asdict(g), **screen.evaluate(g))
        for g in map(lambda x: Genome(*x), product(*SPACE))
    ]
    front = pareto(rows)
    checked = set()
    for r in rows:
        if "overflow" in r:
            continue
        point = objectives(r)
        r["pareto"] = point in front
        if r["pareto"] and point not in checked:
            result = screen.evaluate(Genome(**r["genes"]), True)
            if any(r[k] != v for k, v in result.items()):
                raise ValueError("event mismatch")
            checked.add(point)
    return dict(objectives=OBJECTIVES, verified=len(checked), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
