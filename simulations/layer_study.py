"""Run seeded design trials before computing exhaustive reference scores."""

import json
from simulations.layer_engine import ROOT, TRAIN, evaluate, space
from simulations.layer_search import run
from simulations.layer_policy import grids, Runtime

if __name__ == "__main__":
    search = run(space(), evaluate)
    table = grids(TRAIN)
    scores = search["exhaustive"]["space"]
    for k, v in scores.items():
        if list(v) != [
            sum(rows[k][f] for rows in table.values()) for f in search["objectives"]
        ]:
            raise ArithmeticError(k)
    key = min(scores, key=lambda k: (scores[k][0], k))
    rt = Runtime(key)
    for name in ("S0-0", "S0-1", "oracle"):
        print(key, name, rt.apply(name, TRAIN)["cycles"])
    for name, data in (("search", search), ("training", table)):
        (ROOT / (name + ".json")).write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf8"
        )
