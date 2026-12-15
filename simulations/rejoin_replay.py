"""Cross-check rejoin receipts without rerunning numerical kernels."""

from simulations.rejoin_core import ACTIONS, run, workloads
from simulations.rejoin_native import plans
from simulations.rejoin_study import read, study, digest
from simulations.sharing_replay import load, require
from simulations.sharing_private import stream
from simulations.sharing_fragments import instructions


def audit_native(native):
    ref = load("private")
    case, mapping = plans()
    require(
        list(case) == native["case"]
        and native["model"] == ref["model"]
        and native["program"] == ref["group"]["program"],
        "native identity",
    )
    for action, (steps, expected) in mapping.items():
        row = native["results"][action]
        log = list(instructions(steps, ref["group"]["inputs"]))
        require(
            row["schedule"]
            == [" ".join(map(str, [a, b, len(c), *c])) for a, b, c in steps],
            "schedule",
        )
        require(
            row["instructions"] == len(log) == 8364 and row["stream"] == stream(log),
            "stream",
        )
        require(
            row["model_bytes"] == expected == sum(r[8] for r in log)
            and row["kv_bytes"] == 10616832 == sum(r[10] for r in log),
            "bytes",
        )
        require(
            row["words"] == 2241024
            and row["greedy_match"]
            and row["choices"] == ref["group"]["winners"]
            and not row["failures"],
            "feedback",
        )
        require(
            row["hashes"]
            == {
                k: [lane["probes"][k]["isolated"] for lane in ref["lanes"]]
                for k in ref["lanes"][0]["probes"]
            },
            "hashes",
        )


def audit_split(split):
    data = read(split)
    actual, _ = study(split)
    require(actual == data, "deterministic replay")
    for row, case in zip(data["rows"], workloads(split), strict=True):
        require(row["case"] == list(case), "case")
        for a in ACTIONS:
            result = run(case, a, trace=True)
            steps = [
                (*e["pc"], e["lanes"])
                for e in result["log"]
                if e["kind"] == "execution"
            ]
            cursors = [0] * 4
            for first, last, lanes in steps:
                require(
                    0 <= first < last <= 697 and len(set(lanes)) == len(lanes),
                    "fragment",
                )
                for i in lanes:
                    require(cursors[i] % 697 == first, "PC sequence")
                    cursors[i] += last - first
            require(cursors == [2091] * 4, "coverage")
    return digest(data)


if __name__ == "__main__":
    audit_native(read("native"))
    for split in ("train", "validation", "test"):
        print(split, audit_split(split))
