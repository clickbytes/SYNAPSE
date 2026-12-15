"""Generate a standalone comparison from the three disjoint splits."""

from pathlib import Path
import argparse
import json
from simulations.rejoin_core import ACTIONS, run
from simulations.rejoin_study import read

OUTPUT = Path("dashboard/processor/rejoin.html")


def render():
    test = read("test")
    train = read("train")
    summary = {
        k: d["summary"]
        for k, d in (
            ("train", train),
            ("validation", read("validation")),
            ("test", test),
        )
    }
    history = [
        {k: v for k, v in agent.items() if k != "actions"}
        for agent in train["policy"]["agents"]
    ]
    kv = read("kv")
    samples = []
    for r in kv["rows"]:
        row = {k: v for k, v in r.items() if k not in ("central", "near", "small")}
        for name in ("central", "near", "small"):
            row[name] = {
                k: {
                    metric: r[name][k][metric]
                    for metric in (
                        "end",
                        "intervals",
                        "model",
                        "kv_link",
                        "kv_backing",
                        "attention",
                    )
                }
                for k in ("J", "S")
            }
        samples.append(row)
    for r in test["rows"]:
        r.pop("paid")
        r.pop("choices")
        for a in ACTIONS:
            result = run(tuple(r["case"]), a, trace=True)
            r["fixed"][a]["events"] = [
                [
                    e["start"],
                    e["cycles"],
                    "".join("IBCD"[i] for i in e["lanes"]),
                    *e["pc"],
                ]
                for e in result["log"]
                if e["kind"] == "execution"
            ]
    data = dict(
        summary=summary,
        history=history,
        kv=samples,
        rows=test["rows"],
        report=read("accounting"),
        shards=read("shards"),
        native=read("native"),
    )
    text = Path(__file__).with_name("rejoin.html").read_text(encoding="utf8")
    return text.replace(
        "@DATA@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    html = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != html:
            raise ValueError("outdated rejoin explorer")
        print("Rejoin dashboard matches receipts")
    else:
        OUTPUT.write_text(html, encoding="utf8", newline="\n")
