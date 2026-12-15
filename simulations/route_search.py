"""Blind, equal-budget search over legal eleven-bit route organizations.

Scores are nonnegative integer (cycles, backing bytes, link byte-hops) triples.
Every evaluation executes the supplied deterministic evaluator. The exhaustive
reference is constructed only after every optimizer has finished.
"""

from random import Random
from time import perf_counter


METHODS = ("random", "evolution", "RL-A", "hybrid", "Q-learning")
BITS = 11
ALPHA = 0.5
EPSILON = 0.25


def _dominates(a, b):
    return a != b and all(x <= y for x, y in zip(a, b))


def _frontier(scores):
    return [
        key
        for key, point in scores.items()
        if not any(_dominates(other, point) for other in scores.values())
    ]


def _mutate(rng, remaining, scores):
    parents = []
    for parent in _frontier(scores):
        neighbors = [
            key for key in remaining if sum(a != b for a, b in zip(key, parent)) == 1
        ]
        if neighbors:
            parents.append((parent, neighbors))
    if not parents:
        return rng.choice(remaining), None
    parent, neighbors = rng.choice(parents)
    return rng.choice(neighbors), parent


def _actions(prefix, remaining):
    """Mask illegal and previously evaluated completions."""
    return [
        prefix + bit
        for bit in "01"
        if any(key.startswith(prefix + bit) for key in remaining)
    ]


def _td(table, key, reward, remaining):
    """One reverse sweep over sampled transitions, discount one.

    Each transition uses the feasible actions at its occurrence, before the
    completed genome leaves the mask. Only the terminal transition is paid.
    Prefix values aggregate over changing masks and observed Pareto sets.
    """
    for length in range(BITS, 0, -1):
        edge = key[:length]
        target = (
            reward
            if length == BITS
            else max(
                table.get(successor, (0, 0.0))[1]
                for successor in _actions(edge, remaining)
            )
        )
        count, value = table.get(edge, (0, 0.0))
        table[edge] = count + 1, value + ALPHA * (target - value)


def _policy(rng, remaining, table):
    """Each nonempty prefix identifies the (prior prefix, next bit) edge."""
    prefix = ""
    for _ in range(BITS):
        actions = _actions(prefix, remaining)
        if rng.random() >= EPSILON:
            values = {a: table.get(a, (0, 0.0))[1] for a in actions}
            best = max(values.values())
            actions = [a for a in actions if values[a] == best]
        prefix = rng.choice(actions)
    return prefix


def _learn(table, key, reward):
    for length in range(1, BITS + 1):
        edge = key[:length]
        count, value = table.get(edge, (0, 0.0))
        table[edge] = count + 1, value + (reward - value) / (count + 1)


def _evaluate(evaluate, key):
    point = tuple(evaluate(key))
    if (
        len(point) != 3
        or any(type(x) is not int or x < 0 for x in point)
        or point[0] == 0
    ):
        raise ValueError(f"invalid objectives for {key}: {point}")
    return point


def _trial(keys, evaluate, method, seed, budget):
    start = perf_counter()
    rng = Random(seed)
    remaining = list(keys)
    scores, table, history = {}, {}, []
    evaluation_seconds = training_seconds = 0.0
    for step in range(1, budget + 1):
        parent = None
        if step == 1 or method == "random":
            key, action = rng.choice(remaining), "uniform"
        elif method == "evolution" or (method == "hybrid" and step % 2 == 0):
            key, parent = _mutate(rng, remaining, scores)
            action = "mutation" if parent else "restart"
        else:
            key = _policy(rng, remaining, table)
            action = "Q-learning" if method == "Q-learning" else "RL-A"
        # A mask failure aborts instead of silently resampling for free.
        if key not in remaining:
            raise ValueError(f"illegal or duplicate proposal: {key}")
        before = perf_counter()
        point = _evaluate(evaluate, key)
        evaluation_seconds += perf_counter() - before
        reward = None
        if method in ("RL-A", "hybrid", "Q-learning"):
            before = perf_counter()
            reward = int(not any(_dominates(p, point) for p in scores.values()))
            if method == "Q-learning":
                _td(table, key, reward, remaining)
            else:
                _learn(table, key, reward)
            training_seconds += perf_counter() - before
        remaining.remove(key)
        scores[key] = point
        history.append(
            dict(
                step=step,
                key=key,
                score=point,
                action=action,
                parent=parent,
                reward=reward,
            )
        )
    elapsed = perf_counter() - start
    cost = dict(
        method=method,
        seed=seed,
        host_seconds=elapsed,
        evaluation_seconds=evaluation_seconds,
        optimizer_seconds=elapsed - evaluation_seconds,
        training_seconds=training_seconds,
    )
    trial = dict(
        method=method,
        seed=seed,
        evaluations=len(scores),
        invalid=0,
        duplicates=0,
        extra_training_queries=0,
        history=history,
    )
    return trial, cost


def run(keys, evaluate, budget=64, seeds=(11, 23, 47, 71, 97)):
    """Return scores and histories separately from host wall-clock costs.

    Training time is a subset of optimizer time. Trial costs exclude post-hoc
    scoring. Cycle regret and Pareto recall are fractions, not percentages.
    """
    keys, seeds = list(keys), list(seeds)
    if any(
        not isinstance(k, str) or len(k) != BITS or set(k) - set("01") for k in keys
    ) or len(keys) != len(set(keys)):
        raise ValueError("expected distinct legal eleven-bit strings")
    if type(budget) is not int or not 1 <= budget <= len(keys):
        raise ValueError("budget exceeds the legal space or is not positive")
    if (
        not seeds
        or any(type(s) is not int for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("expected distinct integer seeds")
    keys.sort()
    trials, costs = [], []
    for seed in seeds:
        for method in METHODS:
            trial, cost = _trial(keys, evaluate, method, seed, budget)
            trials.append(trial)
            costs.append(cost)

    start = perf_counter()
    space = {key: _evaluate(evaluate, key) for key in keys}
    evaluation_seconds = perf_counter() - start
    winners = _frontier(space)
    optimum = min(point[0] for point in space.values())
    exhaustive = dict(
        space=space,
        evaluations=len(keys),
        frontier=winners,
        best_cycles=optimum,
        invalid=0,
        duplicates=0,
    )
    timing = dict(
        trials=costs,
        exhaustive_seconds=perf_counter() - start,
        exhaustive_evaluation_seconds=evaluation_seconds,
    )
    for trial in trials:
        covered = 0
        best = None
        for row in trial["history"]:
            key = row["key"]
            if row["score"] != space[key]:
                raise ValueError(f"non-reproducible evaluation for {key}")
            covered += int(key in winners)
            best = space[key][0] if best is None else min(best, space[key][0])
            metrics = dict(
                best_cycles=best,
                covered=covered,
                recall=covered / len(winners),
                cycle_regret=(best - optimum) / optimum,
            )
            row.update(metrics)
        trial.update(metrics)
    return dict(
        budget=budget,
        seeds=seeds,
        epsilon=EPSILON,
        objectives=["cycles", "backing", "link_hops"],
        exhaustive=exhaustive,
        trials=trials,
        timing=timing,
    )
