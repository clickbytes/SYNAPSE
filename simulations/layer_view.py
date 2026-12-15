"""Build the offline comparison from archived receipts."""

import json
from pathlib import Path
from simulations.layer_engine import ROOT, TRAIN, stack


def render():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))

    p = read("policy")
    phases = {**read("training"), **p["validation"]["grid"], **p["final"]["grid"]}
    data = dict(
        search=read("search"),
        phases=phases,
        trace=stack(p["key"], TRAIN[0], depth=1, detail=True)[0]["events"],
        adaptive=p["final"]["plans"],
        numeric=read("numeric")["misses"],
    )
    return (
        Path(__file__)
        .with_name("layer.html")
        .read_text(encoding="utf8")
        .replace(
            "@DATA@", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    (ROOT.parents[1] / "dashboard/processor/layers.html").write_text(
        render(), encoding="utf8"
    )
