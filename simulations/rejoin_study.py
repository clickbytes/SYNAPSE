"""Evaluate the frozen rejoin workload matrix one split at a time."""

from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import argparse
from simulations.rejoin_core import ACTIONS, workloads, run
from simulations.rejoin_policy import decisions, train, label
from simulations.sharing_study import ROOT as PRIOR

ROOT = Path("experiments/rejoin")
TRAIN_DIGEST = "f7bcb5182ae8ee9ee246e3d0998c5c862693ee876b401976b8459da976f77421"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def regress():
    rows = json.loads((PRIOR / "interrupt.json").read_text())["cases"]
    count = 0
    for row in rows:
        if row["period"] != 4 or row["switch"] != 4096:
            continue
        name = row["organization"]
        case = (
            row["bus"],
            0 if name == "packed" else int(name.split("-")[1]),
            *row["delay"],
        )
        for action, r in (
            ("S", row),
            ("base", row["baseline"]),
            ("isolated", row["isolated"]),
        ):
            result = run(case, action, trace=True)
            for k, v in dict(
                intervals="intervals",
                end="makespan",
                model="model",
                done="completion",
                arrival="arrival",
                cycles="cycles",
            ).items():
                if result[k] != r[v]:
                    raise ValueError((case, action, k, result[k], r[v]))
            count += 1
    if count != 96:
        raise ValueError("coverage")
    return count


def qualify(out, base, solo):
    out["protected"] = all(
        100 * x <= 105 * y
        for x, y in zip(out["intervals"], solo["intervals"], strict=True)
    )
    out["joint"] = (
        out["intervals"][0] < base["intervals"][0]
        and 100 * out["end"] <= 105 * base["end"]
    )
    out["qualified"] = out["joint"] and out["protected"]
    return out


def pareto(rows):
    def score(x):
        return x["intervals"][0], x["end"], x["model"]

    def dominates(a, b):
        x, y = score(a), score(b)
        return x != y and all(u <= v for u, v in zip(x, y, strict=True))

    return [
        k for k, r in rows.items() if not any(dominates(a, r) for a in rows.values())
    ]


def evaluate(split, case):
    base = run(case, "base")
    solo = run(case, "isolated")

    def options(paid):
        return {a: qualify(run(case, a, paid), base, solo) for a in ACTIONS}

    fixed = options(False)
    paid = options(True)
    states = [v.pop("state") for v in [*fixed.values(), *paid.values()]]
    if any(v != states[0] for v in states):
        raise ValueError("post-decision observation")
    for a in ACTIONS:
        if paid[a]["end"] - fixed[a]["end"] != (16 if states[0] else 0):
            raise ValueError("policy service")
    win = (
        fixed["J"]["joint"]
        and fixed["J"]["model"] < fixed["S"]["model"]
        and states[0] is not None
    )
    return dict(
        split=split,
        case=list(case),
        state=states[0],
        base=base,
        isolated=solo,
        fixed=fixed,
        paid=paid,
        mechanism=win,
        front=pareto(fixed),
    )


def report(rows, policy):
    results = {}
    for row in rows:
        fixed = row["fixed"]
        oracle = max(ACTIONS, key=lambda a: label(fixed[a]))
        choices = [(a, a, False) for a in ACTIONS] + [
            ("oracle", oracle, False),
            *decisions(policy, row["case"], row["state"]),
        ]
        row["choices"] = {}
        for name, a, paid in choices:
            item = row["paid" if paid else "fixed"][a]
            row["choices"][name] = a
            r = results.setdefault(name, Counter())
            r.update(
                dict(
                    joint=int(item["joint"]),
                    qualified=int(item["qualified"]),
                    protected=int(item["protected"]),
                    ttft=item["intervals"][0],
                    cycles=item["end"],
                    response=item["response"],
                    model=item["model"],
                    control=item["control"],
                    gap=int(fixed[oracle]["qualified"]) - int(item["qualified"]),
                )
            )
    return {k: dict(v) for k, v in results.items()}


def study(split):
    controls = regress()
    if split != "train":
        locked = read("train")
        if digest(locked) != TRAIN_DIGEST:
            raise ValueError("training receipt drift")
        policy = locked["policy"]
        if locked["policy_sha"] != digest(policy):
            raise ValueError("policy drift")
        if (
            split == "test"
            and digest(read("validation"))
            != "d476be0cc9dd5235bcd80469de35ceb8682a898b49a5431c9cf30ddceba1bfab"
        ):
            raise ValueError("validation receipt drift")
        if split == "test" and read("validation")["policy_sha"] != locked["policy_sha"]:
            raise ValueError("validation drift")
    rows = [evaluate(split, case) for case in workloads(split)]
    timing = []
    if split == "train":
        policy, timing = train(rows)
    summary = report(rows, policy)
    result = dict(
        split=split,
        controls=controls,
        policy_sha=digest(policy),
        rows=rows,
        summary=summary,
        mechanism=sum(r["mechanism"] for r in rows),
        triggered=sum(r["state"] is not None for r in rows),
    )
    if split == "train":
        result["policy"] = policy
    return result, timing


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "validation", "test"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--times", type=Path)
    opt = p.parse_args()
    output, times = study(opt.split)
    if opt.times and times:
        with opt.times.open("x") as f:
            json.dump(times, f, indent=2)
    if opt.check:
        if output != read(opt.split):
            raise ValueError("archive drift")
        print(opt.split, output["triggered"], output["mechanism"], output["policy_sha"])
    else:
        print(json.dumps(output, separators=(",", ":"), allow_nan=False))
