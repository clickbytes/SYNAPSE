"""Descriptive bootstrap, conditional on trials from a single process."""

import json
import sys
from pathlib import Path
import numpy as np
from benchmarks.paired import dump
from simulations.reference import BASE


def interval(x, rng):
    a = np.asarray(x)
    medians = np.median(rng.choice(a, (10000, len(a))), axis=1)
    return list(np.quantile(medians, [0.025, 0.975]))


def main(root):
    rng = np.random.default_rng(42)
    out = {}
    included={str(r["context"]) for r in json.loads((BASE/"summary.json").read_text())["rows"]}
    for d in sorted(root.glob("[0-9]*")):
        if d.name not in included:
            continue
        for b in ["cpu", "gpu"]:
            rows = list(map(json.loads, (d / (b + ".jsonl")).read_text().splitlines()))[
                1:
            ]
            out[d.name + "-" + b] = dict(
                pp_ms=interval([r["prefill_ms"] for r in rows], rng),
                tg_ms=interval([sum(r["decode_ms"]) for r in rows], rng),
            )
    for file in ("hierarchy", "device"):
        groups = {}
        for r in map(json.loads, (BASE / (file + ".jsonl")).read_text().splitlines()):
            k = ".".join(str(r[x]) for x in ["op", "cpu", "threads", "bytes"] if x in r)
            groups.setdefault(k, []).append(r.get("ns", r.get("ms")))
        out[file] = {k: interval(v, rng) for k, v in groups.items()}
    dump(BASE / "bootstrap.json", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
