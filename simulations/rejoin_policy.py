"""Finite action tables. Training episodes and test decisions never share labels."""

from collections import defaultdict
from fractions import Fraction
from random import Random
from time import perf_counter
from simulations.rejoin_core import ACTIONS

METHODS = ("random", "unseen", "epsilon")
SEEDS = (17, 41, 79, 131, 211)
STOPS = (128, 256, 512)


def label(out):
    return int(out["qualified"]), -out["end"], -out["intervals"][0]


def choose(values):
    def score(a):
        rows = values[a]
        return tuple(Fraction(sum(v), len(rows)) for v in zip(*rows, strict=True))

    return max(
        (a for a in ACTIONS if a in values and values[a]), key=score, default="F"
    )


def table(values):
    return [[*k, choose(v)] for k, v in sorted(values.items())]


def nearest(rows, key):
    if not rows:
        return "F"
    b, s, p, j = key
    eligible = [r for r in rows if r[1] == s]
    if not eligible:
        return "F"

    def distance(r):
        return (abs(r[0] - b), r[0], abs(r[2] - p), r[2], abs(r[3] - j), r[3])

    return min(eligible, key=distance)[4]


def collect():
    return defaultdict(lambda: defaultdict(list))


def full(episodes):
    global_actions = defaultdict(list)
    static, adaptive = collect(), collect()
    for row in episodes:
        for a in ACTIONS:
            global_actions[a].append(label(row["fixed"][a]))
            static[tuple(row["case"][:2]) + (0, 0)][a].append(label(row["fixed"][a]))
            if row["state"]:
                adaptive[tuple(row["state"])][a].append(label(row["paid"][a]))
    return dict(
        global_action=choose(global_actions),
        static=table(static),
        supervised=table(adaptive),
    )


def order(ids, seed):
    if not ids:
        raise ValueError("no triggered training cases")
    rng = Random(seed)
    seq = []
    while len(seq) < max(STOPS):
        batch = list(ids)
        rng.shuffle(batch)
        seq.extend(batch)
    return seq[: max(STOPS)]


def fit(episodes, method, seed):
    if method not in METHODS:
        raise ValueError("method")
    rng = Random(seed + 100003)
    ids = [i for i, x in enumerate(episodes) if x["state"]]
    history = []
    records = collect()
    seen = set()
    qualified = 0
    for step, i in enumerate(order(ids, seed), 1):
        row = episodes[i]
        key = tuple(row["state"])
        values = records[key]
        fresh = [a for a in ACTIONS if a not in values]
        if method == "random":
            a = rng.choice(ACTIONS)
        elif fresh:
            a = rng.choice(fresh)
        elif method == "unseen" or rng.random() < 0.2:
            a = rng.choice(ACTIONS)
        else:
            a = choose(values)
        reward = label(row["paid"][a])
        values[a].append(reward)
        seen.add((i, a))
        qualified += reward[0]
        if step in STOPS:
            history.append(
                dict(
                    queries=step,
                    distinct=len(seen),
                    cache_hits=step - len(seen),
                    states=len(records),
                    qualifications=qualified,
                    labels=sum(map(len, records.values())),
                )
            )
    return dict(method=method, seed=seed, history=history, actions=table(records))


def train(episodes):
    if not episodes or any(x["split"] != "train" for x in episodes):
        raise ValueError("training split")
    times = []
    start = perf_counter()
    policy = full(episodes)
    times.append(dict(method="full", seconds=perf_counter() - start))
    policy["agents"] = []
    for seed in SEEDS:
        for method in METHODS:
            start = perf_counter()
            policy["agents"].append(fit(episodes, method, seed))
            times.append(dict(method=method, seed=seed, seconds=perf_counter() - start))
    return policy, times


def decisions(policy, case, state):
    header = tuple(case[:2]) + (0, 0)
    yield "global", policy["global_action"], False
    yield "static", nearest(policy["static"], header), False

    def select(rows):
        if not state:
            return "F"
        return nearest(rows, state)

    yield "supervised", select(policy["supervised"]), True
    for agent in policy["agents"]:
        yield f"{agent['method']}-{agent['seed']}", select(agent["actions"]), True
