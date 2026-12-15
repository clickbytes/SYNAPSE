"""Separate A1 coefficient diagnostic and Level T engineering smoke search."""
import random
import runpy
from itertools import combinations
from time import perf_counter

from simulations import search
from simulations.events import simulate


def sensitivity():
    """Keep the original predictor and all its costs in an isolated namespace."""
    predict = runpy.run_path(search.__file__)["predict"]
    namespace = predict.__globals__
    describe = namespace["describe"]
    # Counterfactual timing only. E.g. I cannot partition 12 across 8 channels.
    namespace["describe"] = lambda genome: dict(describe(genome), invalid="")
    baseline = dict(clusters=12, units=12, lanes=128, mhz=1400, local_kib=512,
                    channels=8, link_bytes=256)
    if describe(dict(baseline, family="D"))["id"] != "2c325a5f1672a16ff76c":
        raise ValueError("A1 dimensions changed")
    policies = namespace["POLICY"]
    original = policies.copy()
    d = original["D"]
    cases = {"nominal": original}
    for fields in (("matrix",), ("vector",), ("matrix", "vector")):
        cases["equal_" + "_".join(fields)] = {
            k: p._replace(**{f: getattr(d, f) for f in fields})
            for k, p in original.items()}
    for factor in (.8, 1.2):
        cases[f"D_x{factor}"] = dict(original, D=d._replace(
            matrix=d.matrix * factor, vector=d.vector * factor))
    result = []
    reference = {}
    for scenario, changed in cases.items():
        policies.update(changed)
        times = {k: predict(dict(baseline, family=k), 512) for k in policies}
        for i, phase in enumerate(("prefill", "decode32")):
            ms = {k: t[i] for k, t in times.items()}
            nominal = reference.setdefault(phase, ms)
            flips = [a + b for a, b in combinations(ms, 2)
                     if (ms[a] - ms[b]) * (nominal[a] - nominal[b]) < 0]
            result.append(dict(scenario=scenario, phase=phase, times_ms=ms,
                               ranking="".join(sorted(ms, key=ms.get)), flips=flips))
    return result


# Configurations outside the old families. Link width, SRAM bandwidth and
# control costs are not objectives. Do not interpret the frontier as PPA.
SPACE = dict(units=(1, 2), lanes=(2, 4, 8, 16, 32), banks=(2, 4, 8),
             issue=(1, 2), queue=(2, 4, 8), dma=(1, 2))


def frontier(points):
    legal = [p for p in points if not p["invalid"]]
    return [p for p in legal if not any(
        q["cycles"] <= p["cycles"] and q["lanes"] <= p["lanes"] and
        (q["cycles"], q["lanes"]) != (p["cycles"], p["lanes"]) for q in legal)]


def sweep(rows):
    """Equal calls including duplicate and infeasible designs, no learned model."""
    points, runs = [], []
    for seed in (17, 43, 101):
        for method in ("random", "evolution"):
            start = perf_counter()
            rng = random.Random(seed)
            history = []
            for generation in range(8):
                parents = frontier(history)
                if method == "evolution" and generation >= 3 and parents:
                    config = rng.choice(parents)["config"].copy()
                    field = rng.choice(list(SPACE))
                    config[field] = rng.choice([x for x in SPACE[field] if x != config[field]])
                else:
                    config = {k: rng.choice(v) for k, v in SPACE.items()}
                point = dict(method=method, seed=seed, generation=generation,
                             config=config, lanes=config["units"] * config["lanes"],
                             invalid="", cycles=None)
                try:
                    point["cycles"] = simulate(rows, **config)["cycles"]
                except ValueError as exc:
                    if not str(exc).startswith("SRAM bank "):
                        raise
                    point["invalid"] = str(exc)
                history.append(point)
            runs.append(dict(method=method, seed=seed, evaluations=len(history),
                             invalid=sum(bool(p["invalid"]) for p in history),
                             duplicates=len(history) - len({tuple(p["config"].items()) for p in history}),
                             host_seconds=perf_counter() - start, training_seconds=0,
                             high_fidelity_evaluations=0))
            points.extend(history)
    winners = frontier(points)
    for p in points:
        p["pareto"] = p in winners
    return dict(points=points, runs=runs)


def run(rows):
    return dict(sensitivity=sensitivity(), **sweep(list(rows)))
