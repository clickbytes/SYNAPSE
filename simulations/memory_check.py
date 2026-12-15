"""Audit link and backing traffic using the frozen Qwen layer and C-0092 seed."""

from pathlib import Path
import tempfile
import json
from hashlib import sha256
import subprocess
import sys
import numpy as np
from simulations.residency import ROOT, KV, LENGTHS

FIELDS = "initial_local initial_backing local_write local_read backing_write backing_read to_memory to_processor".split()
ROUTES = ("central", "pinned", "nearby")


def verify(row):
    n = row["positions"]
    pin = min(n, 4) if row["route"] == "pinned" else 0
    side = row["route"] == "nearby"
    spill = int(n > pin)
    expected = [
        pin * KV,
        (n - pin) * KV,
        (1 - spill) * KV,
        pin * KV,
        spill * KV,
        (n - pin) * KV,
        spill * KV + side * 16384,
        16384 if side else (n - pin) * KV,
    ]
    for k, target in zip(FIELDS, expected, strict=True):
        if row[k] != target:
            raise ValueError((k, row))


def run(trace):
    data = trace.read_bytes()
    if (
        sha256(data).hexdigest()
        != json.loads((ROOT / "online-execution.json").read_text())["trace_sha256"]
    ):
        raise ValueError("wrong Qwen trace")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        probes = path / "layer.bin"
        np.frombuffer(data, dtype="<f4").reshape(4, -1)[:, :10240].tofile(probes)
        exe = path / "check.exe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                Path(__file__).with_suffix(".cpp"),
                "-o",
                exe,
            ],
            check=True,
        )
        lines = subprocess.check_output([exe, probes], text=True).splitlines()
    result = []
    for line in lines:
        real, n, index, *values = map(int, line.split())
        row = dict(
            real=bool(real),
            positions=n,
            route=ROUTES[index],
            **dict(zip(FIELDS, values, strict=True)),
        )
        verify(row)
        row["link"] = row["to_memory"] + row["to_processor"]
        result.append(row)
    expected = [
        (real, n, route)
        for real in (True, False)
        for n in (
            range(1, 5) if real else sorted(set(LENGTHS) | {2, 3, 8, 9, 16, 64, 256})
        )
        for route in ROUTES
    ]
    if [(r["real"], r["positions"], r["route"]) for r in result] != expected:
        raise ValueError("coverage")
    return result


def check_full(folder):
    """Match every memory-side event to P1 KV_WRITE or ATTENTION."""
    from simulations.p1_reuse import read, ARCHIVE

    if json.loads((folder / "check.json").read_text()) != json.loads(
        (ROOT / "online-check.json").read_text()
    ):
        raise ValueError("Qwen numerical mismatch")
    if (
        sha256((folder / "trace.f32").read_bytes()).hexdigest()
        != json.loads((ROOT / "online-execution.json").read_text())["trace_sha256"]
    ):
        raise ValueError("probe digest")
    stream = read(folder / "stream.txt")
    if stream != read(ARCHIVE / "stream.txt"):
        raise ValueError("instruction drift")
    rows = read(folder / "stream.txt.traffic")
    ops = [r for r in stream if r[3] in (5, 6)]
    for event, op in zip(rows, ops, strict=True):
        payload = op[-1]
        transfers = (
            [payload, 0, payload, 0] if op[3] == 5 else [0, payload, 16384, 16384]
        )
        if event != [op[0], op[2], op[7], 0, 0, *transfers]:
            raise ValueError("transfer mismatch")
    totals = [sum(col) for col in zip(*rows)][3:]
    return dict(zip(FIELDS[2:], totals, strict=True))


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
