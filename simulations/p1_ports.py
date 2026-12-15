"""Frozen C-0082 replay with explicit packed bank ownership."""

from itertools import product
from pathlib import Path
import json
from simulations.p1_timing import Hardware, BankPolicy, simulate, checked_stream


def compare(stream, baseline):
    results = []
    for shared, early, buffers in product((False, True), (False, True), (1, 2)):
        policy = BankPolicy(shared, early)
        run = simulate(stream, Hardware(buffers=buffers), policy=policy)
        control = baseline["single" if buffers == 1 else "double"]
        if run["hardware"] != control["hardware"]:
            raise ValueError("different machine")
        for actual, prior in zip(run["tokens"], control["tokens"], strict=True):
            for key in prior:
                if key == "cycles" and (shared or early):
                    continue
                if actual[key] != prior[key]:
                    raise ValueError(f"changed {key}")
        cycles = [t["cycles"] for t in run["tokens"]]
        results.append(
            dict(
                shared=shared,
                early=early,
                buffers=buffers,
                allocated=run["allocated"],
                cycles=cycles,
                total=sum(cycles),
            )
        )
    return results


if __name__ == "__main__":
    folder = Path("experiments/phase2/p1")
    stream = checked_stream(folder, Path("dist/q.gguf"))
    baseline = json.loads((folder / "timing.json").read_text())
    print(json.dumps(compare(stream, baseline), indent=2))
