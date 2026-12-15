"""Cross-check archived I-0006 receipts without a compiler, GGUF or synthesis tools."""

from itertools import product
from hashlib import sha256
import json
from simulations.stack_area import cost, SOURCE, SHA
from simulations.stack_study import ROOT, summarize, expected
from simulations.writeback import contrast
from simulations.all_positions import METHODS, PROMPTS, PROBES, FRESH, aggregate, TOL


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def timing():
    wb = read("writeback")
    screens = {"single": read("pipeline"), "parity": wb["parity"], "dual": wb["dual"]}
    matches = {}
    keys = ("length", "balanced", "contexts", "words", "issue", "adder")
    for mode, s in screens.items():
        required = set(
            product(
                (2560, 9728), (False, True), (1, 2, 4, 8, 16), (48, 224), (1, 2), (1, 4)
            )
        )
        check(s["multiplier"] == 2, "multiplier")
        for r in s["rows"]:
            key = tuple(r[k] for k in keys)
            check(key in required, "wave coverage")
            required.remove(key)
            n, b, c, w, q, a = key
            capacity = w // max(2 if mode == "parity" else 1, c)
            check(r["legal"] == (r["peak_words"] <= capacity), "storage")
            if not r["legal"]:
                continue
            v = r["wave"]
            check(v["bits"] == expected(n, b)[:c], "fixture arithmetic")
            check(v["reads"] == v["writes"] == (2 * n - 1) * c, "word traffic")
            check(
                v["cycles"] * q >= 2 * n * c
                and v["cycles"] >= (2 * n - 1) * c / (1 if mode == "single" else 2),
                "resource floor",
            )
            check(
                r["cycles"] == v["cycles"] * (16 // c)
                and r["operand_bytes"] == 128 * n
                and r["stack_bytes"] == 128 * (2 * n - 1)
                and r["output_bytes"] == 64,
                "tile",
            )
            if (c, w, q, a) == (16, 224, 2, 4):
                matches[mode, n, b] = v
        check(
            not required and sum(r["legal"] for r in s["rows"]) == s["admitted"] == 140,
            "admission",
        )
        check(summarize(s["rows"]) == s["points"], "selection")
    check(contrast(screens) == wb["comparison"], "contrast")
    area = read("area")
    check(
        area["library"] == SHA
        and area["source"] == sha256(SOURCE.read_text().encode()).hexdigest(),
        "mapping inputs",
    )
    check(area["comparisons"] == cost(area["rows"], wb), "area")
    data = read("real")
    required = set(product(("gate", "up", "down"), range(4), (False, True), screens))
    for r in data["rows"]:
        k = tuple(r[f] for f in ("projection", "position", "balanced", "organization"))
        check(k in required, "actual coverage")
        required.remove(k)
        v = matches[k[3], 9728 if k[0] == "down" else 2560, k[2]]
        check(
            r["legal"]
            and r["cycles"] == v["cycles"]
            and r["trace_sha256"] == v["trace_sha256"] == r["synthetic_trace_sha256"],
            "trace",
        )
        check(
            len(r["bits"]) == 16 and r["bits"] == r["expected_bits"], "real arithmetic"
        )
    check(not required and data["all_words_match"], "transfer")
    return screens


def numerical(d):
    old = read("../fanout/stack")
    check(
        d["model"] == old["model"] == read("real")["model"]
        and d["atol"] == d["rtol"] == TOL,
        "identities",
    )
    check(d["native"]["trace"] == read("../fanout/native")["trace"], "trace input")
    reg = d["regression"]
    failures = []
    for i, ref in [(str(i), r["outputs"]) for i, r in enumerate(old["records"])] + [
        ("last_logits", old["logits"])
    ]:
        for m in METHODS:
            if reg["sha256"][i][m] != ref[m]["sha256"]:
                failures.append([i, m])
    check(reg["failures"] == failures and len(reg["sha256"]) == 37, "regression")
    ps = d["prompts"]
    check(set(ps) == set(PROMPTS) and d["probes"] == list(PROBES), "coverage")
    check(
        d["causality"]["checks"] == len(METHODS) * (36 * len(PROBES) + 1),
        "causality coverage",
    )
    native = d["native"]
    check(
        native["argmax_mismatches"]
        == [
            i
            for i, (a, b) in enumerate(
                zip(
                    native["rankings"],
                    ps["R"]["logits"]["rankings"]["fp32"],
                    strict=True,
                )
            )
            if a["top1"] != b["top1"]
        ],
        "native ranking",
    )
    for k, p in ps.items():
        logits = p["logits"]
        check(
            len(logits["unequal_words_between_orders"]) == 4
            and all(0 <= x <= 151936 for x in logits["unequal_words_between_orders"]),
            "word comparisons",
        )
        for method in METHODS:
            ranks = logits["rankings"][method]
            check(
                len(ranks) == 4
                and all(
                    len(set(r["top5"])) == 5
                    and r["top1"] == r["top5"][0]
                    and r["margin"] >= 0
                    for r in ranks
                ),
                "rankings",
            )
        check(
            p["tokens"] == list(PROMPTS[k])
            and len(p["layers"]) == 36
            and p["logits"]["vocabulary"] == 151936,
            "geometry",
        )
        check(p["summary"] == aggregate(ps, {k: range(4)}), "prompt summary")
        for layer in p["layers"]:
            check(layer.keys() == p["logits"]["errors"].keys(), "method coverage")
            for probes in layer.values():
                check(
                    len(probes) == len(PROBES)
                    and all(len(a) == len(b) == 4 for a, b in probes),
                    "probe geometry",
                )
    check(
        d["fresh_positions"] == {k: list(v) for k, v in FRESH.items()}
        and d["fresh"] == aggregate(ps, FRESH),
        "fresh",
    )
    repeat = read("repeat")

    def digest(x):
        return sha256(
            json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    check(repeat["shared_entries_equal"] and digest(d) == repeat["full"], "full run")
    pilot = json.loads(json.dumps(d))
    for p in pilot["prompts"].values():
        del p["logits"]["vocabulary"], p["logits"]["unequal_words_between_orders"]
    del pilot["native"]["argmax_mismatches"]
    check(digest(pilot) == repeat["pilot"], "pilot run")
    return d["fresh"]


if __name__ == "__main__":
    timing()
    print(
        "Verified 480 configurations, 72 real waves and six stack mappings against archived summaries."
    )
    print(numerical(read("numeric")))
