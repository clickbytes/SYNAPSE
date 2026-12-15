"""Reproduce the registered private-context service comparison."""

from collections import Counter
import argparse
import json
from itertools import product
from pathlib import Path
from simulations.sharing_admission import PATTERNS, SCALES, dispatch, simulate
from simulations.sharing_oracle import optimal
from simulations.sharing_tiles import Machine
from simulations.sharing_service import storage, validate, account
from simulations.sharing_check import check, check_witness

ROOT = Path("experiments/sharing")


def enrich(h, run, baseline):
    metrics = Counter()
    for r in run["passes"]:
        v = account(h, tuple(r["positions"]))
        metrics.update(v)
        metrics["control"] += r["control"]
        metrics["occupied"] += len(r["lanes"]) * (r["end"] - r["start"])
    if metrics["cycles"] + metrics["control"] != run["makespan"]:
        raise ValueError("unexpected idle")
    if metrics["ops"] != 697 * 12:
        raise ValueError("coverage")
    scores = run["intervals"][0]
    ref = baseline["intervals"][0]
    protected = all(100 * a <= 105 * b for a, b in zip(scores, ref, strict=True))
    strict = all(a <= b for a, b in zip(scores, ref, strict=True))
    faster = run["makespan"] < baseline["makespan"]
    return dict(
        **run,
        totals=dict(metrics),
        protected=protected,
        win=faster and protected,
        zero_slowdown_win=faster and strict,
        interactive_ratio=max(a / b for a, b in zip(scores, ref, strict=True)),
        saved=baseline["makespan"] - run["makespan"],
        max_response=max(run["response"]),
        sum_response=sum(run["response"]),
    )


def design(mode, store):
    return mode if mode != "decoded" else mode + "-" + str(store)


def model(h, scale):
    def service(ages):
        return account(h, ages)["cycles"]

    def offline(ages):
        return service(ages) + dispatch(len(ages), 0, scale)

    return service, offline


def compare():
    rejected = []
    for rows in (16, 8):
        memory = storage(Machine("isolated", 32, rows=rows))
        if memory["legal"]:
            break
        rejected.append(dict(rows=rows, **memory))
    else:
        raise ValueError("insufficient memory")
    cases = []
    bounds = []
    controls = []
    for bus in (8, 16, 32, 64):
        base = Machine("isolated", bus, rows=rows)
        configurations = [base, Machine("packed", bus, rows=rows)] + [
            Machine("decoded", bus, rows=rows, store=s) for s in (128, 512, 2048)
        ]
        for h in configurations:
            controls.append(
                dict(
                    bus=bus, organization=design(h.mode, h.store), verified=validate(h)
                )
            )
        for scale, pattern in product(SCALES, PATTERNS):
            reference = simulate(model(base, scale)[0], "serial", pattern, scale)
            for h in configurations:
                service, offline = model(h, scale)
                name = design(h.mode, h.store)
                bound = None
                if pattern == "together" and scale == 2 and h != base:
                    solo = [offline((i,)) for i in range(3)]
                    bound = optimal(offline, solo)
                    check_witness(bound, offline, solo)
                    bounds.append(dict(bus=bus, organization=name, **bound))
                for policy in ("serial",) if h == base else ("greedy", "guard"):
                    schedule = simulate(service, policy, pattern, scale)
                    check(schedule, policy, pattern, scale, service)
                    result = enrich(h, schedule, reference)
                    if (
                        bound
                        and result["protected"]
                        and result["makespan"] < bound["cycles"]
                    ):
                        raise ValueError("beat oracle")
                    cases.append(
                        dict(
                            bus=bus,
                            organization=name,
                            policy=policy,
                            scale=scale,
                            pattern=pattern,
                            **result,
                        )
                    )
    screen = [
        r
        for r in cases
        if r["policy"] == "guard" and r["scale"] == 2 and r["pattern"] == "together"
    ]
    return dict(
        rows=rows,
        storage=memory,
        rejected=rejected,
        controls=controls,
        bounds=bounds,
        simultaneous=dict(
            count=len(screen),
            wins=sum(r["win"] for r in screen),
            strict=sum(r["zero_slowdown_win"] for r in screen),
        ),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compare()
    if args.check:
        if data != json.loads((ROOT / "service.json").read_text()):
            raise ValueError("service drift")
        print(data["simultaneous"])
    else:
        print(json.dumps(data, separators=(",", ":"), allow_nan=False))
