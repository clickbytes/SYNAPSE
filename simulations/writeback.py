"""Separate increased write service from arithmetic changes."""

import argparse
import json
from fractions import Fraction
from simulations.stack_study import ROOT, run


def contrast(screens):
    keys = ("words", "issue", "adder")
    out = []
    for i, base in enumerate(screens["single"]["points"]):
        row = {k: base[k] for k in keys}
        for name, screen in screens.items():
            point = screen["points"][i]
            if any(row[k] != point[k] for k in keys):
                raise ValueError("budget mismatch")
            row[name] = {}
            for order in ("forward", "balanced"):
                a = base[order]["cycles"]
                b = point[order]["cycles"]
                row[name][order] = dict(
                    cycles=b,
                    saved=a - b,
                    min_clock_ratio=str(Fraction(b, a)),
                    max_clock_loss=(a - b) / a,
                )
            row[name]["winner"] = (
                "tie"
                if point["delta"] == 0
                else "forward"
                if point["delta"] > 0
                else "balanced"
            )
        out.append(row)
    target = next(p for p in out if (p["words"], p["issue"], p["adder"]) == (224, 2, 4))
    return dict(
        points=out,
        strict_both=all(
            target["parity"][k]["saved"] > 0 for k in ("forward", "balanced")
        ),
    )


def study():
    baseline = json.loads((ROOT / "pipeline.json").read_text())
    if json.loads(json.dumps(run())) != baseline:
        raise ValueError("single-port replay failed")
    screens = {"single": baseline}
    for org in ("parity", "dual"):
        other = run(org)
        for a, b in zip(baseline["rows"], other["rows"], strict=True):
            keys = (
                "length",
                "words",
                "issue",
                "adder",
                "balanced",
                "contexts",
                "legal",
                "peak_words",
            )
            if any(a[k] != b[k] for k in keys):
                raise ValueError("changed workload")
            if a["legal"] and a["wave"]["bits"] != b["wave"]["bits"]:
                raise ValueError("arithmetic changed")
        screens[org] = other
    return dict(
        parity=screens["parity"], dual=screens["dual"], comparison=contrast(screens)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = json.dumps(study(), indent=2)
    if args.check:
        if json.loads(output) != json.loads((ROOT / "writeback.json").read_text()):
            raise ValueError("writeback drift")
        print("Matched all native wave schedules and bank controls.")
    else:
        print(output)
