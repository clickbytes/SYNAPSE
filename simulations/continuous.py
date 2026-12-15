"""Service-only sequence replay with one charged reset and continuous phase."""

from functools import lru_cache
from itertools import product
import json
from simulations.joined import build, sequence, step, ROOT


def run():
    prior = json.loads((ROOT / "joined.json").read_text())
    rows = []
    for design in prior["designs"]:
        r, b = design["r"], design["b"]
        store = build(r, b)
        clock = lru_cache(maxsize=16384)(step)
        for width, stalled in product((2560, 4096, 9728), (False, True)):
            cases = {
                p: sequence(store, r, b, width, stalled, 4, p, clock)
                for p in ("drain", "activation", "both")
            }
            first = design["service"][int(stalled)][str(width)]
            for name, case in cases.items():
                if (
                    len(case["boundaries"]) != 4
                    or case["cycles"] != case["boundaries"][-1] + 1
                ):
                    raise ArithmeticError("boundary count")
                if name == "drain" and (
                    case["boundaries"][0] != first or case["early_activation_chunks"]
                ):
                    raise ArithmeticError("isolated baseline")
                if name != "both" and case["early_weight_beats"]:
                    raise ArithmeticError("weight boundary")
            rows.append(dict(r=r, b=b, width=width, stalled=stalled, cases=cases))
        clock.cache_clear()
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
