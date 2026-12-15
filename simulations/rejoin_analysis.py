"""Audit all split decisions, conditional movement costs and functional gates."""

from collections import Counter
import argparse
import json
from hashlib import sha256
from statistics import median
import numpy as np
from simulations.rejoin_core import ACTIONS, run
from simulations.rejoin_policy import METHODS, SEEDS
from simulations.rejoin_study import read
from simulations.rejoin_long import tokens, CHECKS, check_traffic, repeated
from simulations.sharing_replay import require

ENVELOPES = (15, 25, 50, 75, 150, 250)


def numeric(receipt):
    require(
        receipt["model"] == read("native")["model"] and receipt["tolerance"] == 2e-5,
        "numeric input",
    )
    require(receipt["malformed_rejected"] == ["short", "nan"], "malformed control")
    cases = receipt["cases"]
    rows = []
    prefix = []
    controls = 0
    for name in ("periodic", "unique"):
        case = cases[name]
        ids = case["ids"]
        require(
            ids == tokens(name == "periodic") and repeated(ids) == case["first_repeat"],
            "input trace",
        )
        require(
            sha256(np.array(ids, dtype="<u4").tobytes()).hexdigest()
            == case["token_sha"],
            "token digest",
        )
        require(set(case["control"]) == {"q", "k", "v"}, "control coverage")
        for misses, maximum in case["control"].values():
            require(len(misses) == len(maximum) == 4, "prefix shape")
            controls += sum(misses)
        for n, r in zip(CHECKS, case["rows"], strict=True):
            require(r["n"] == n, "length")
            for j, mode in enumerate(("central", "near")):
                check_traffic(n, j, r[mode]["traffic"])
            require(
                (r["unequal"] == 0) == (r["central"]["sha"] == r["near"]["sha"]),
                "placement equality",
            )
            rows.append(r)
    for a, b in zip(cases["periodic"]["rows"], cases["unique"]["rows"], strict=True):
        if a["n"] <= 997 and any(
            a[k]["sha"] != b[k]["sha"] for k in ("central", "near")
        ):
            prefix.append(a["n"])
    require(prefix == receipt["shared_prefix_mismatch"], "prefix continuity")
    results = [r[k]["errors"] for r in rows for k in ("central", "near")]
    return dict(
        control_misses=controls,
        prefix=prefix,
        values=len(results) * 4096,
        misses=sum(a[0] for a, b in results),
        peak=max(b[0] for a, b in results),
        unequal=sum(r["unequal"] for r in rows),
    )


def accounting(case, action):
    r = run(case, action, trace=True)
    u = r["usage"]
    kv = u["kv_read"] + u["kv_write"]
    descriptor = 384 if r["state"] and action in ("J", "S", "R") else 0
    return dict(
        backing=r["model"] + kv,
        link=r["model"] + kv,
        local=r["local"] + 7292928 + descriptor,
        decoded=r["decoded"],
        coefficients=u["decode"] * 128,
        cycles=r["end"],
        control=r["control"],
    )


def delta(a, b):
    return {k: a[k] - b[k] for k in a}


def kv_counts(x):
    return dict(
        backing=x["model"] + x["kv_backing"],
        link=x["model"] + x["kv_link"],
        local=x["local"],
        decoded=x["decoded"],
        coefficients=x["coefficients"],
        cycles=x["end"],
        control=x["control"],
    )


def ceilings(values):
    # At exactly 1 GHz, watts × cycles × 1000 is the energy budget in pJ.
    return [w * values["cycles"] * 1000 / values["backing"] for w in ENVELOPES]


def split_report(d):
    rows = d["rows"]
    summary = d["summary"]
    learners = {}
    for m in METHODS:
        rates = [summary[f"{m}-{seed}"]["qualified"] for seed in SEEDS]
        learners[m] = dict(
            scores=rates, median=median(rates), low=min(rates), high=max(rates)
        )
    return dict(
        cases=len(rows),
        triggered=d["triggered"],
        mechanism=d["mechanism"],
        also_qualified=sum(
            r["mechanism"] and r["fixed"]["J"]["qualified"] for r in rows
        ),
        j_slower_first=sum(
            r["fixed"]["J"]["intervals"][0] > r["fixed"]["S"]["intervals"][0]
            for r in rows
        ),
        j_saves=sum(r["fixed"]["J"]["model"] < r["fixed"]["S"]["model"] for r in rows),
        j_faster=sum(r["fixed"]["J"]["end"] < r["fixed"]["S"]["end"] for r in rows),
        front=dict(Counter(a for r in rows for a in r["front"])),
        learners=learners,
    )


def analyze():
    train, validation, test = (read(k) for k in ("train", "validation", "test"))
    require(
        all(x["policy_sha"] == train["policy_sha"] for x in (validation, test)),
        "policy changed",
    )
    reports = {d["split"]: split_report(d) for d in (train, validation, test)}
    costs = []
    for row in test["rows"]:
        case = tuple(row["case"])
        counters = {a: accounting(case, a) for a in ACTIONS}
        costs.append(
            dict(
                case=list(case),
                counters=counters,
                saved_by_join=delta(counters["S"], counters["J"]),
                backing_ceiling={a: ceilings(counters[a]) for a in ACTIONS},
            )
        )
    placement = read("kv")
    kv = []
    for r in placement["rows"]:
        if (r["history"], r["bus"], r["recurrence"]) != (4096, 32, 4):
            continue
        for a in ("J", "S"):
            c, n = [kv_counts(r[k][a]) for k in ("central", "near")]
            kv.append(
                dict(
                    store=r["store"],
                    num=r["num"],
                    buffers=r["buffers"],
                    action=a,
                    saved_by_near=delta(c, n),
                    ratio=n["cycles"] / c["cycles"],
                    per_cycle_headroom=(c["link"] - n["link"]) / n["cycles"],
                )
            )
    require(len(kv) == 16, "placement coverage")
    return dict(
        splits=reports,
        threshold=24,
        passed=len(test["rows"]) == 96 and test["mechanism"] >= 24,
        numerical=numeric(read("long")),
        watts=list(ENVELOPES),
        costs=costs,
        placement=kv,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = analyze()
    if args.check:
        require(read("accounting") == result, "cost drift")
        print(result["passed"], result["numerical"])
    else:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
