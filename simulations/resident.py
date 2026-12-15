"""Continuous request replay with explicit staging ownership."""

from collections import Counter
from itertools import product
from pathlib import Path
import json
import subprocess
import tempfile
from simulations.cell_area import ROOT

DESIGNS = ((4, 64), (4, 128), (8, 64))


def evaluate(cases, *, account=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "resident.exe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                *(["-DP1_ACCOUNT"] if account else []),
                Path(__file__).with_suffix(".cpp"),
                "-o",
                exe,
            ],
            check=True,
        )
        data = "".join(" ".join(map(str, map(int, key))) + "\n" for key in cases)
        output = subprocess.check_output([exe], input=data, text=True, timeout=240)
    return {
        k: tuple(map(int, v.split()))
        for k, v in zip(cases, output.splitlines(), strict=True)
    }


def workload():
    from simulations.request_enable import load, simulate, Hardware, ceil

    stream, events, _ = load()
    h = Hardware()
    baseline = simulate(stream, h)
    work = [Counter() for _ in range(4)]
    fixed = [0] * 4
    for row, event in zip(stream, events, strict=True):
        pos, pc, op, d, a, _, weight, n, kv = row
        if not pc:
            regs = {}
        if op == "MATVEC":
            w = regs[a]
            stride, rem = divmod(weight * 256, n * w)
            if rem or n % 16 or w % 256:
                raise ArithmeticError("shape")
            work[pos][n // 16, w, stride] += 1
            fixed[pos] += 1 + ceil(w * 4, 128)
        else:
            fixed[pos] += event[4] - event[3]
        if n:
            regs[d] = n
    for pos, (hist, token) in enumerate(zip(work, baseline["tokens"], strict=True)):
        if (
            sum(hist.values()) != 253
            or sum(k[0] * count for k, count in hist.items()) != token["tiles"]
            or sum(k[0] * 16 * k[1] * count for k, count in hist.items())
            + 36 * 8192 * (pos + 1)
            != token["macs"]
        ):
            raise ArithmeticError("work")
    if len(stream) != 2788 or any(hist != work[0] for hist in work):
        raise ArithmeticError("coverage")
    return work[0], fixed, baseline["allocated"]


def run():
    from simulations.request_enable import Hardware

    work, fixed, base = workload()
    prior = json.loads((ROOT / "continuous.json").read_text())
    controls = {
        (4, x["width"], 144, x["r"], x["b"], 0, x["stalled"], joint): x["cases"][name]
        for x in prior
        for joint, name in enumerate(("drain", "both"))
    }
    settings = list(product(DESIGNS, (32, 64, 128), (False, True)))
    cases = list(controls) + [
        (*shape, r, b, bus, s, j)
        for (r, b), bus, s in settings
        for shape in work
        for j in range(2)
    ]
    results = evaluate(cases)
    for k, c in controls.items():
        if results[k] != (c["cycles"], c["early_weight_beats"]):
            raise ArithmeticError("C-0116")
    rows = []
    for (r, b), bus, s in settings:
        storage = base + 420 * r + 512 + 128 + 1024 + 1036
        if storage > Hardware().capacity:
            raise ValueError("capacity")
        pair = []
        for j in range(2):
            elapsed = early = 0
            for shape, freq in work.items():
                t, e = results[(*shape, r, b, bus, s, j)]
                elapsed += freq * t
                early += freq * e
            if not j and early:
                raise ArithmeticError("early transfer")
            pair.append(
                dict(
                    prefill=3 * elapsed + sum(fixed[:3]),
                    decode=elapsed + fixed[3],
                    total=4 * elapsed + sum(fixed),
                    early_beats=4 * early,
                )
            )
        rows.append(
            dict(
                r=r,
                b=b,
                bus=bus,
                stalled=s,
                storage=storage,
                pair=pair,
                saving=1 - pair[1]["total"] / pair[0]["total"],
            )
        )
    return dict(controls=len(controls), fixed=fixed, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
