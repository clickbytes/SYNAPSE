"""Locked validation cases and native projection cross-check."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import subprocess
import json
import sys
from simulations.discovery_engine import HW, ROOT, simulate
from simulations.discovery_search import _space, frontier, OBJECTIVES

LOCK = ("110011", "111011")


def scenarios():
    yield "baseline", HW
    for field, values in dict(
        backing_width=[16, 64],
        scratch_width=[128, 512],
        fallback=[32, 64, 96],
        start=[1, 16],
    ).items():
        for value in values:
            yield f"{field}={value}", replace(HW, **{field: value})


def holdout():
    if tuple(json.loads((ROOT / "search.json").read_text())["frontier"]) != LOCK:
        raise ValueError("shortlist changed")
    result = []
    for label, hw in scenarios():
        for width in (32, 128):
            points = {}
            for key, g in _space().items():
                row = simulate(g, 1152, 2, width, hw=hw)
                points[key] = {k: row[k] for k in OBJECTIVES}
            best = min(x["cycles"] for x in points.values())
            result.append(
                dict(
                    case=label,
                    width=width,
                    frontier=frontier(points),
                    fastest=[k for k, x in points.items() if x["cycles"] == best],
                    points=points,
                )
            )
    return result


def native(trace, model):
    import numpy as np
    from gguf import GGUFReader, dequantize
    from benchmarks.paired import sha
    from simulations.discovery_numeric import _error

    pins = json.loads((ROOT / "numeric.json").read_text())
    raw = trace.read_bytes()
    if sha256(raw).hexdigest() != pins["trace_sha256"] or sha(model) != pins["model"]:
        raise ValueError("unexpected inputs")
    (t,) = [t for t in GGUFReader(model).tensors if t.name == pins["tensor"]]
    if t.tensor_type.name != "Q4_K" or t.data.shape != (2560, 2304):
        raise ValueError("format")
    x = np.frombuffer(raw, dtype="<f4").reshape(4, -1)[:, 6144:10240]
    oracle = (
        x.astype(np.float64) @ dequantize(t.data, t.tensor_type).astype(np.float64).T
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        t.data.tofile(p / "weights")
        x.tofile(p / "snapshots")
        exe = p / "owners.exe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                Path(__file__).with_name("owners.cpp"),
                "-o",
                exe,
            ],
            check=True,
        )
        counters = subprocess.check_output(
            [exe, p / "weights", p / "snapshots", p / "result"], text=True
        ).splitlines()
        outputs = np.fromfile(p / "result", dtype="<f4").reshape(2, 4, 2560)
    rows = []
    for i, (owner, line, data) in enumerate(zip(LOCK, counters, outputs, strict=True)):
        reads, partials, macs = map(int, line.split())
        rows.append(
            dict(
                owner=owner,
                weight_bytes=reads,
                partial_bytes=partials,
                macs=macs,
                accounted=(reads, partials, macs) == (5898240, i * 327680, 41943040),
                error=_error(data, oracle),
            )
        )
    return rows


if __name__ == "__main__":
    reports = native(Path(sys.argv[1]), Path(sys.argv[2]))
    cases = holdout()
    result = dict(
        context=1152,
        requests=2,
        native=reports,
        cases=cases,
        retained=sum(bool(set(LOCK) & set(x["frontier"])) for x in cases),
        always_fastest=[k for k in LOCK if all(k in x["fastest"] for x in cases)],
    )
    print(json.dumps(result, indent=2, allow_nan=False))

    if len(reports) != 2 or any(
        not r["accounted"] or r["error"]["misses"] or r["error"]["values"] != 10240
        for r in reports
    ):
        raise SystemExit("Native verification failed, retain the receipt")
