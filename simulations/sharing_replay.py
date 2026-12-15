"""Cross-check archived P1 hashes, traffic and interrupted service without a model."""

import json
from simulations.sharing_fragments import instructions, plan
from simulations.sharing_private import expected, stream, START, PCS, STEPS, ROOT
from simulations.p1_reuse import ARCHIVE, read
from simulations.sharing_study import compare
from simulations.sharing_interrupt import study


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def audit(p, fragments):
    frozen = json.loads((ARCHIVE / "check.json").read_text())
    require(p["model"] == fragments["model"] == frozen["model"], "model")
    template = read(ARCHIVE / "stream.txt")[: PCS * STEPS]
    group = p["group"]
    require(len(p["lanes"]) == len(group["inputs"]) == 4, "contexts")
    require(group["program"] == fragments["program"], "ISA")
    totals = []
    for i, r in enumerate(p["lanes"] + [group]):
        starts = START if i == 4 else [START[i]]
        n = len(starts)
        require(
            len(r["winners"]) == n
            and r["inputs"]
            == [
                [start, *w[:-1]] for start, w in zip(starts, r["winners"], strict=True)
            ],
            "feedback",
        )
        require(
            r["words"] == 560256 * n and r["program"] == group["program"], "geometry"
        )
        log = list(expected(template, r["inputs"]))
        require(r["stream"] == stream(log) and r["instructions"] == len(log), "routing")
        positions = [
            dict(
                model=sum(x[8] for x in log if x[0] // n == age),
                kv=sum(x[10] for x in log if x[0] // n == age),
            )
            for age in range(STEPS)
        ]
        require(positions == r["positions"], "position traffic")
        totals.append(sum(x["model"] for x in positions))
        if i != 4:
            require(r["winners"][0] == group["winners"][i], "private choices")
            require(
                set(r["probes"])
                == set("q k v attention residual gate up output logits".split()),
                "probe set",
            )
            for probe in r["probes"].values():
                require(
                    probe["unequal"] == [0] * 3
                    and probe["isolated"] == probe["shared"],
                    "different words",
                )
    require(
        sum(totals[:4]) == p["serial_bytes"]
        and totals[4] == p["shared_bytes"]
        and 10 * totals[4] <= 3 * sum(totals[:4]),
        "budget",
    )
    require(
        p["passed"] and p["routes_match"] and p["unequal_words"] == 0, "functional gate"
    )
    for name in ("mixed", "suspended"):
        record = fragments["results"][name]
        steps, model = plan(name)
        log = list(instructions(steps, group["inputs"]))
        require(
            record["schedule"]
            == [" ".join(map(str, [a, b, len(c), *c])) for a, b, c in steps],
            "schedule",
        )
        require(
            record["stream"] == stream(log)
            and len(log) == record["instructions"] == 8364,
            "instruction trace",
        )
        require(
            sum(x[8] for x in log) == record["model_bytes"] == model
            and sum(x[10] for x in log) == record["kv_bytes"] == 10616832,
            "traffic",
        )
        require(
            record["greedy_match"]
            and record["choices"] == group["winners"]
            and record["words"] == group["words"]
            and not record["failures"],
            "fragment feedback",
        )
        require(
            record["hashes"]
            == {
                k: [lane["probes"][k]["isolated"] for lane in p["lanes"]]
                for k in p["lanes"][0]["probes"]
            },
            "fragment hashes",
        )


def replay():
    audit(load("private"), load("fragments"))
    data = compare()
    require(data == load("service"), "admission drift")
    print(
        "Private, mixed and suspended traces match. Guarded gate", data["simultaneous"]
    )
    for transfer, name in enumerate(("interrupt", "transfer")):
        d = study(bool(transfer))
        require(d == load(name), "timing drift")
        print(name, d["wins"], "joint wins,", d["protected"], "protected of 32")


if __name__ == "__main__":
    replay()
