"""Evaluate runtime layout selection without exposing future service to policies."""

from random import Random
from time import perf_counter
from statistics import median
import json
from simulations.layer_engine import (
    ROOT,
    TRAIN,
    VALID,
    FINAL,
    layers,
    stack,
    total,
    space,
    ceil,
)


def flip(key, c):
    return key[:2] + str(int(c)) + key[3:]


def label(case):
    return "/".join(map(str, case))


def grids(cases):
    return {label(c): {k: total(stack(k, c)) for k in space()} for c in cases}


def regret(table, keys):
    result = {}
    for key in keys:
        losses = [
            rows[key]["cycles"] / min(x["cycles"] for x in rows.values()) - 1
            for rows in table.values()
        ]
        result[key] = dict(median=median(losses), worst=max(losses))
    return result


def threshold(layer):
    matrices = [x["shape"] for x in layer.values() if len(x["shape"]) == 2]
    return sum(t[1] - t[0] for t in matrices) > 0


def route_cost(layer, width):
    n = sum(x["bytes"] for x in layer.values() if len(x["shape"]) == 2)
    return 32 + 2 * (4 + ceil(n, 256)) + 4 + ceil(n, width)


class Runtime:
    def __init__(self, key):
        self.key = key
        self.memo = {}
        self.phase = {}
        for phase in ("prefill", "decode"):
            self.phase[phase] = min(
                (0, 1),
                key=lambda col: sum(
                    self.price(case, col) for case in TRAIN if case[0] == phase
                ),
            )

    def service(self, case, col):
        if (case, col) not in self.memo:
            self.memo[case, col] = stack(flip(self.key, col), case)
        return self.memo[case, col]

    def price(self, case, col):
        return sum(x["cycles"] for x in self.service(case, col))

    def apply(self, name, cases, table=None):
        adaptive = name in ("S1", "S2", "S3", "S4", "RL-B")
        cycles = overhead = switches = redistributed = 0
        modes = [None] * 36
        pressure = False
        history = []
        for case in cases:
            start = cycles
            # A request comprises the complete synchronized batch.
            if name == "RL-B":
                action = choose(table, case)
            decisions = []
            for i, layer in enumerate(layers()):
                if name == "oracle":
                    col = min((0, 1), key=lambda x: self.service(case, x)[i]["cycles"])
                elif name == "class oracle":
                    col = min(
                        (0, 1),
                        key=lambda x: sum(
                            self.price(c, x) for c in cases if c[0] == case[0]
                        ),
                    )
                elif name == "S1":
                    col = self.phase[case[0]]
                elif name == "S2":
                    col = case[4] < 64
                elif name == "S3":
                    col = case[4] < 64 and threshold(layer)
                elif name == "S4":
                    col = pressure
                elif name == "RL-B":
                    col = action
                else:
                    col = int(name[-1])
                row = self.service(case, int(col))[i]
                cost = 0
                if adaptive:
                    if row["scratch"] + 128 * 36 > 32 * 1024**2 // (
                        8 if self.key[5] == "1" else 4
                    ):
                        raise ValueError("configuration")
                    cost = 64 + ceil(row["cycles"], 100)
                    if modes[i] is not None and modes[i] != col:
                        switches += 1
                        cost += route_cost(layer, case[4])
                        redistributed += sum(
                            t["bytes"] for t in layer.values() if len(t["shape"]) == 2
                        )
                modes[i] = col
                pressure = 2 * row["link"] > case[4] * row["cycles"]
                decisions.append(str(int(col)))
                overhead += cost
                cycles += row["cycles"] + cost
            history.append(
                dict(
                    workload=label(case),
                    layouts="".join(decisions),
                    cycles=cycles - start,
                )
            )
        return dict(
            name=name,
            cycles=cycles,
            overhead=overhead,
            switches=switches,
            redistributed=redistributed,
            config_bytes=128 * 36 if adaptive else 0,
            history=history,
        )


def observe(c):
    return (c[0], c[4] < 64)


def choose(table, c):
    return min((0, 1), key=lambda a: table.get((observe(c), a), (0, 0))[1])


def train(runtime, seed):
    rng = Random(seed)
    q = {}
    previous = None
    log = []
    for i in range(24):
        c = rng.choice(TRAIN)
        a = rng.randrange(2) if rng.random() < 0.2 else choose(q, c)
        paid = sum(
            x["cycles"] + 64 + ceil(x["cycles"], 100) for x in runtime.service(c, a)
        )
        if previous is not None and previous != a:
            paid += sum(route_cost(layer, c[4]) for layer in layers())
        previous = a
        k = observe(c), a
        n, v = q.get(k, (0, 0))
        q[k] = n + 1, v + (paid - v) / (n + 1)
        log.append(dict(step=i, case=label(c), action=a, reward=-paid))
    return q, log


def run(search):
    scores = search["exhaustive"]["space"]
    key = min(scores, key=lambda k: (scores[k][0], k))
    rt = Runtime(key)
    learned = []
    for seed in (11, 23, 47):
        start = perf_counter()
        q, log = train(rt, seed)
        learned.append((seed, q, log, perf_counter() - start))
    result = dict(
        key=key, training=[dict(seed=s, history=h, seconds=t) for s, q, h, t in learned]
    )
    for split, cases in (("validation", VALID), ("final", FINAL)):
        table = grids(cases)
        for k in space():
            if any(row[k]["macs"] != row[key]["macs"] for row in table.values()):
                raise ArithmeticError("work mismatch")
        plans = [
            rt.apply(name, cases)
            for name in (
                "S0-0",
                "S0-1",
                "class oracle",
                "oracle",
                "S1",
                "S2",
                "S3",
                "S4",
            )
        ]
        for seed, q, _, _ in learned:
            policy = rt.apply("RL-B", cases, q)
            policy["name"] += f"-{seed}"
            plans.append(policy)
        fixed = min(p["cycles"] for p in plans[:2])
        bound = plans[3]["cycles"]
        best = min(p["cycles"] for p in plans[4:])
        if any(p["cycles"] - p["overhead"] < bound for p in plans):
            raise ArithmeticError("oracle")
        result[split] = dict(
            plans=plans,
            grid=table,
            regret=regret(table, space()),
            oracle_gain=1 - bound / fixed,
            best_paid_gain=1 - best / fixed,
        )
    result["ceilings"] = {}
    for c, rows in result["final"]["grid"].items():
        row = rows[key]
        result["ceilings"][c] = {
            w: dict(
                pJ_per_MAC=1000 * w * row["cycles"] / row["macs"],
                pJ_per_backing_byte=1000 * w * row["cycles"] / row["backing"],
            )
            for w in (15, 25, 50, 75, 150, 250)
        }
    return result


if __name__ == "__main__":
    print(json.dumps(run(json.loads((ROOT / "search.json").read_text())), indent=2))
