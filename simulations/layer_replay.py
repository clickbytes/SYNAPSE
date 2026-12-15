"""Read-only replay of archived schedules and search. Host clocks are descriptive."""

import json
from simulations import layer_audit, layer_search, layer_policy, layer_view
from simulations.layer_engine import ROOT, TRAIN, evaluate, space


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def check(name, data):
    if read(name) != json.loads(json.dumps(data)):
        raise ValueError(name)


def main():
    check("regression", layer_audit.run())
    search = layer_search.run(space(), evaluate)
    search["timing"] = read("search")["timing"]
    check("search", search)
    check("training", layer_policy.grids(TRAIN))
    policy = layer_policy.run(search)
    for row, old in zip(policy["training"], read("policy")["training"]):
        row["seconds"] = old["seconds"]
    check("policy", policy)
    if layer_view.render() != (
        ROOT.parents[1] / "dashboard/processor/layers.html"
    ).read_text(encoding="utf8"):
        raise ValueError("dashboard")
    print("Discovery III schedules, search, policies and dashboard match.")


if __name__ == "__main__":
    main()
