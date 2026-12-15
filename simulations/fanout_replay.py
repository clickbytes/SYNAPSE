"""Audit stored receipts and rerun packet comparisons without the model."""

import json
from simulations.fanout import ROOT
from simulations.fanout_view import PAGE, read, render
from simulations.fanout_control import study


def require(test, what):
    if not test:
        raise ValueError(what)


def main():
    require(json.loads(json.dumps(study())) == read("control"), "packet replay")
    require(render() == PAGE.read_text(encoding="utf8"), "dashboard")
    selection = read("selection")
    validation = read("validation")
    options = set(selection["methods"]) - {"forward", "full64"}

    def key(k):
        x = selection["methods"][k]["vs_fp64"]["output"]
        return x["misses"], x["max_abs"], k

    selected = min(options, key=key)
    require(selected == validation["chosen"] == selection["chosen"], "selection")
    require(set(selection["tokens"]).isdisjoint(validation["tokens"]), "holdout")
    m = validation["methods"]
    require(
        validation["strictly_fewer"]
        == (
            m[selected]["vs_fp64"]["output"]["misses"]
            < m["forward"]["vs_fp64"]["output"]["misses"]
        ),
        "comparison",
    )
    rc = read("receivers")
    lib = rc["library"]
    for stream in rc["streams"].values():
        for r in stream["rows"]:
            loads = r["owners"] if r["top"] == "bus" else 1
            require(
                r["rising_links"] + r["falling_links"] == r["toggles"], "transitions"
            )
            calc = lib["pin_ff"] * loads * lib["volts"] ** 2 * r["rising_links"] / 1000
            require(abs(calc - r["receiver_pJ"]) < 1e-8, "charge")
    stack, native = read("stack"), read("native")
    require([x["index"] for x in stack["records"]] == list(range(36)), "layers")
    require(
        stack["records"][-1]["outputs"]["fp32"]["sha256"]
        == native["fp32_state_sha256"],
        "state",
    )
    require(stack["logits"]["fp32"]["sha256"] == native["fp32_logits_sha256"], "head")
    smoke = json.loads((ROOT.parent / "phase2/packed-smoke.json").read_text())
    for k in ("model", "tokens"):
        require(smoke[k] == native[k] == stack[k], "identity")
    require(
        stack["logits"]["fp32"]["top1"]
        == smoke["argmax"][-1]
        == native["native_top5"][0],
        "endpoint",
    )
    for x in stack["logits"].values():
        for k, r in x.items():
            if k.startswith("vs_"):
                require(
                    r["values"] == 151936
                    and sum(r["misses_by_position"]) == r["misses"],
                    "logit coverage",
                )
    print(
        "Packet replay, selection, charging arithmetic, head hashes and dashboard verified."
    )


if __name__ == "__main__":
    main()
