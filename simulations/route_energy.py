"""Verify joint budgets and expose physical break-even conditions without assuming device coefficients."""

import json
from fractions import Fraction
from math import isclose
from simulations.route_study import ROOT


def audit(data, chosen):
    report = {}
    for k, cases in data["details"].items():
        totals = {}
        for case in cases:
            r = case["events"]
            if set(map(int, case["bounds"])) != {15, 25, 50, 75, 150, 250}:
                raise ValueError("budgets")
            for watts, b in case["bounds"].items():
                budget = int(watts) * r["cycles"] * 1000
                spent = 0
                if b["total_pJ"] != budget:
                    raise ValueError("total")
                for f in (
                    "macs",
                    "backing",
                    "link",
                    "local",
                    "control",
                    "reduction_adds",
                ):
                    if r[f]:
                        if not isclose(b["sole"][f] * r[f], budget) or not isclose(
                            b["joint"][f] * r[f] * 12, budget
                        ):
                            raise ValueError("ceiling")
                        spent += b["joint"][f] * r[f]
                    elif b["sole"][f] is not None or b["joint"][f] is not None:
                        raise ValueError("inactive")
                if (
                    not isclose(spent + b["remaining_pJ"], budget)
                    or spent > budget * 0.5000001
                ):
                    raise ValueError("joint")
            for f, n in r.items():
                if f != "scratch":
                    totals[f] = totals.get(f, 0) + n
        if [totals[f] for f in ("cycles", "backing", "link")] != data["variants"][
            "2/1"
        ]["scores"][k]:
            raise ValueError("aggregation")
        report[k] = totals
    ref = report[chosen]
    result = {}
    for k, r in report.items():
        delta = {
            f: r[f] - ref[f]
            for f in ("cycles", "macs", "backing", "local", "control", "reduction_adds")
        }
        delta["other_link"] = (
            r["link"] - r["projection_hops"] - ref["link"] + ref["projection_hops"]
        )
        result[k] = dict(
            delta=delta,
            projection_hop_ratio=str(
                Fraction(r["projection_hops"], ref["projection_hops"])
            ),
            nonprojection_no_smaller=min(delta.values()) >= 0,
        )
    return result


def supplement():
    from simulations.route_engine import FINAL, score
    from simulations.route_study import energy

    data = json.loads((ROOT / "validation.json").read_text())
    chosen = json.loads((ROOT / "selection.json").read_text())["chosen"]
    if audit(data, chosen) != json.loads((ROOT / "energy.json").read_text()):
        raise ValueError("first audit")
    central = {}
    for t in range(4):
        k = "11111011" + format(t, "02b") + "0"
        central[k] = []
        for c in FINAL:
            r = score(k, c)
            central[k].append(dict(events=r, bounds=energy(r)))
    data["details"].update(json.loads(json.dumps(central)))
    return dict(central=central, audit=audit(data, chosen))


if __name__ == "__main__":
    print(json.dumps(supplement(), indent=2))
