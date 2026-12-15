"""Discovery II matched search. Run all blind trials before computing the oracle."""

import json
from itertools import product
from random import Random
from time import perf_counter

from simulations import discovery_engine as discovery

GENES = ("near_kv", "near_weights", "columns", "stream", "threads", "reuse")
OBJECTIVES = ("cycles", "backing", "link")
SEEDS = (11, 23, 47)
BUDGET = 12


def frontier(points):
    """Keep distinct tied genomes. Minimize each summed objective."""

    def dominates(a, b):
        return all(a[k] <= b[k] for k in OBJECTIVES) and any(
            a[k] < b[k] for k in OBJECTIVES
        )

    return [
        key
        for key, point in points.items()
        if not any(dominates(other, point) for other in points.values())
    ]


def _space():
    genomes = discovery.space()
    pool = {"".join(str(int(getattr(g, k))) for k in GENES): g for g in genomes}
    legal = {
        "".join(bits)
        for bits in product("01", repeat=6)
        if bits[3] <= bits[2] and bits[5] <= bits[4]
    }
    if len(genomes) != len(legal) or set(pool) != legal:
        raise ValueError("expected exactly 36 distinct legal genomes")
    return pool


def _evaluate(genome, grid):
    rows = []
    for context, requests, link_width in grid:
        result = discovery.simulate(genome, context, requests, link_width)
        row = dict(context=context, requests=requests, link_width=link_width)
        for key in OBJECTIVES:
            value = result[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid {key} for {genome} at {row}")
            row[key] = value
        rows.append(row)
    return dict(rows=rows, **{k: sum(row[k] for row in rows) for k in OBJECTIVES})


def propose(rng, method, available, observed):
    """Share three initial draws. Mutate one bit of a nondominated design.

    Sample uniformly among parents with unseen legal neighbors, then among
    those neighbors. Restart uniformly when no such parent remains.
    """
    if method == "evolution" and len(observed) >= 3:
        parents = []
        for p in frontier(observed):
            neighbors = [g for g in available if sum(a != b for a, b in zip(p, g)) == 1]
            if neighbors:
                parents.append((p, neighbors))
        if parents:
            parent, candidates = rng.choice(parents)
            return rng.choice(candidates), parent
    return rng.choice(available), None


def run():
    pool = _space()
    grid = list(discovery.scenarios())
    expected = set(product((4, 256, 4096), (1, 4), (32, 128)))
    if len(grid) != len(expected) or set(grid) != expected:
        raise ValueError("scenario grid differs from registration")
    trials, costs = [], []
    for seed, method in product(SEEDS, ("random", "evolution")):
        start = perf_counter()
        rng = Random(seed)
        available, observed, history, elapsed = sorted(pool), {}, [], []
        for step in range(1, BUDGET + 1):
            key, parent = propose(rng, method, available, observed)
            available.remove(key)
            score = _evaluate(pool[key], grid)
            observed[key] = score
            history.append(dict(step=step, genome=key, parent=parent, **score))
            elapsed.append(perf_counter() - start)
        costs.append(
            dict(
                method=method,
                seed=seed,
                cumulative_seconds=elapsed,
                host_seconds=elapsed[-1],
                training_seconds=0,
            )
        )
        trials.append(
            dict(
                method=method,
                seed=seed,
                history=history,
                invalid=0,
                evaluations=BUDGET,
                simulations=BUDGET * len(grid),
            )
        )

    start = perf_counter()
    space = {key: _evaluate(pool[key], grid) for key in sorted(pool)}
    winners = frontier(space)
    timing = dict(exhaustive_seconds=perf_counter() - start, trials=costs)
    for trial in trials:
        covered = 0
        for point in trial["history"]:
            key = point["genome"]
            if point["rows"] != space[key]["rows"]:
                raise ValueError(f"nondeterministic replay for {key}")
            covered += int(key in winners)
            point.update(covered=covered, recall=covered / len(winners))
        trial.update(covered=covered, recall=covered / len(winners))
    return dict(
        genes=list(GENES),
        objectives=list(OBJECTIVES),
        space=space,
        frontier=winners,
        trials=trials,
        timing=timing,
        exhaustive_simulations=len(space) * len(grid),
    )


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
