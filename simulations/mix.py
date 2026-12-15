"""Serial tile sensitivity from paired C-0110 cycles, exact integer comparisons."""

import json
from pathlib import Path

ROOT = Path("experiments/phase2")


def totals(data):
    result = []
    for r in (4, 8):
        for stalled in (False, True):
            (row,) = [
                x for x in data["rows"] if x["r"] == r and x["stalled"] == stalled
            ]
            pairs = row["pairs"]
            n = 693 if stalled else 9
            if len(pairs) != n or any(len(p) != 2 or min(p) <= 0 for p in pairs):
                raise ValueError("phase coverage")
            result.append([sum(col) * (693 // n) for col in zip(*pairs)])
    return result


def mix(values, q, stall):
    if not 0 <= q <= 100 or not 0 <= stall <= 100:
        raise ValueError("fraction")
    return [
        q * ((100 - stall) * a + stall * b)
        + (100 - q) * ((100 - stall) * c + stall * d)
        for a, b, c, d in zip(*values)
    ]


def run():
    data = json.loads((ROOT / "enable-cost.json").read_text())
    values = totals(data)
    sweep = []
    for loss in (0, 5, 10):
        wins = ties = 0
        first = []
        for q in range(101):
            threshold = None
            for s in range(101):
                g, local = mix(values, q, s)
                margin = g * (100 - loss) - local * 100
                wins += margin > 0
                ties += margin == 0
                if margin > 0 and threshold is None:
                    threshold = s
            first.append(threshold)
        g, local = mix(values, 50, 50)
        sweep.append(
            dict(
                loss=loss,
                wins=wins,
                ties=ties,
                first_win=first,
                default_ratio=100 * local / ((100 - loss) * g),
            )
        )
    return dict(totals=values, networks=data["networks"], sweep=sweep)


if __name__ == "__main__":
    print(json.dumps(run()))
