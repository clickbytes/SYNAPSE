"""Replay the first mixed-age training rendezvous without changing P1 kernels."""

import argparse
import json
from pathlib import Path
from simulations.rejoin_core import run, workloads
from simulations.rejoin_study import read
from simulations.sharing_fragments import run as execute


def plans():
    training = read("train")["rows"]
    for row, case in zip(training, workloads("train"), strict=True):
        if row["case"] != list(case):
            raise ValueError("training order")
        if row["state"] and row["state"][2] > 0:
            mapping = {}
            for action in ("J", "R"):
                replay = run(case, action, trace=True)
                if replay["model"] != row["fixed"][action]["model"]:
                    raise ValueError("traffic drift")
                ops = [
                    (*e["pc"], e["lanes"])
                    for e in replay["log"]
                    if e["kind"] == "execution"
                ]
                mapping[action] = ops, replay["model"]
            return case, mapping
    raise ValueError("missing mixed ages")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    args = p.parse_args()
    case, mapping = plans()
    output = execute(args.model, mapping)
    print(json.dumps(dict(case=case, **output), indent=2, allow_nan=False))
