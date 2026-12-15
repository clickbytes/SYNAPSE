"""P1 offline search against an exhaustive discrete reference set."""

from itertools import product
from pathlib import Path
from random import Random
from time import perf_counter
import json
from simulations.p1_timing import Hardware, BankPolicy, simulate, checked_stream

SPACE = ((1, 2), (False, True), (False, True), (4, 8, 16, 32, 64, 128, 256))


def evaluate(stream, genes, explicit=False):
    slots, shared, early, rows = genes
    try:
        run = simulate(
            stream,
            Hardware(buffers=slots, rows=rows),
            policy=BankPolicy(shared, early),
            explicit=explicit,
        )
    except ValueError as exc:
        if str(exc) != "SRAM overflow":
            raise
        return None
    return (
        sum(t["cycles"] for t in run["tokens"]),
        run["allocated"],
        1 if shared else slots,
    )


def frontier(points):
    legal = [(g, v) for g, v in points if v is not None]
    return [
        (g, v)
        for g, v in legal
        if not any(w != v and all(a <= b for a, b in zip(w, v)) for _, w in legal)
    ]


def propose(rng, history, evolve):
    parents = frontier(history) if evolve and len(history) >= 4 else []
    if not parents:
        return tuple(rng.choice(domain) for domain in SPACE)
    genes = list(rng.choice(parents)[0])
    i = rng.randrange(len(SPACE))
    genes[i] = rng.choice([x for x in SPACE[i] if x != genes[i]])
    return tuple(genes)


def search(stream):
    runs = []
    for seed, method in product((17, 43, 101), ("random", "evolution")):
        rng = Random(seed)
        history = []
        start = perf_counter()
        for _ in range(16):
            genes = propose(rng, history, method == "evolution")
            history.append((genes, evaluate(stream, genes)))
        runs.append(
            dict(
                method=method,
                seed=seed,
                seconds=perf_counter() - start,
                training_seconds=0,
                explicit_replays=0,
                invalid=sum(v is None for g, v in history),
                duplicates=len(history) - len({g for g, v in history}),
                history=history,
            )
        )
    start = perf_counter()
    oracle = [(g, evaluate(stream, g)) for g in product(*SPACE)]
    elapsed = perf_counter() - start
    lookup = dict(oracle)
    winners = {v: g for g, v in frontier(oracle)}
    for run in runs:
        if any(lookup[g] != v for g, v in run["history"]):
            raise ValueError("inconsistent evaluation")
        found = {v for _, v in run["history"] if v is not None}
        run["covered"] = len(found.intersection(winners))
        run["best_cycles"] = min((v[0] for v in found), default=None)
    start = perf_counter()
    for v, g in winners.items():
        if evaluate(stream, g, explicit=True) != v:
            raise ValueError("explicit replay mismatch")
    return dict(
        genes=["buffers", "shared", "early", "rows"],
        objectives=["cycles", "bytes", "ports"],
        runs=runs,
        oracle=oracle,
        oracle_seconds=elapsed,
        verified=list(winners.items()),
        verification_seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    stream = checked_stream(Path("experiments/phase2/p1"), Path("dist/q.gguf"))
    print(json.dumps(search(stream), indent=2))
