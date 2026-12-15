"""Build the standalone architecture comparison from archived events."""

import json
from pathlib import Path
from simulations.discovery_engine import ROOT


def render():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    def embed(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )

    search = read("search")
    validation = read("validation")
    meta = dict(
        validation=[
            dict(
                case=t["case"],
                width=t["width"],
                fastest=t["fastest"],
                scores=[t["points"][k]["cycles"] for k in search["frontier"]],
                frontier=t["frontier"],
            )
            for t in validation["cases"]
        ],
        families=read("genome")["families"],
        winners={
            k: [search["space"][k][x] for x in search["objectives"]]
            for k in search["frontier"]
        },
        trials=[[t["method"], t["seed"], t["covered"]] for t in search["trials"]],
    )
    page = Path(__file__).with_name("discovery.html").read_text(encoding="utf8")
    return page.replace("@META@", embed(meta)).replace(
        "@ROWS@", embed(read("comparison")["rows"])
    )


if __name__ == "__main__":
    Path("dashboard/processor/discovery.html").write_text(render(), encoding="utf8")
