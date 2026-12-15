"""Four KV owners with either matched or replicated online attention workers."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from simulations.rejoin_core import machine
from simulations.rejoin_kv import fast
from simulations.rejoin_long import CHECKS, digest, errors, materialized, projections
from simulations.rejoin_study import read
from simulations.sharing_replay import require
from simulations.sharing_service import storage

LENGTHS = CHECKS[2:]


def sizes(n):
    if n < 4:
        raise ValueError("empty partition")
    return [n // 4 + int(i < n % 4) for i in range(4)]


def service(n, workers, rec, link):
    if workers not in (8, 32) or rec not in (1, 4) or link not in (32, 128):
        raise ValueError("provision")
    waves = 32 // workers
    local = storage(machine(32, 0))["total"] + 4 * (16384 + 33280 + 65536) + 16384
    require(local <= 4194304, "storage")
    owners = []
    for length in sizes(n):
        bank = [0, 0]
        bus = compute = 0
        for i, start in enumerate(range(0, length, 4)):
            m = min(length - start, 4)
            slot = i % 2
            bus = max(bus, bank[slot]) + 12 + m * 8192 // 16
            compute = max(bus, compute) + m * (
                8192 // 32 + waves * (128 * rec + 2 + 32 + 384)
            )
            bank[slot] = compute
        owners.append(compute)
    fixed = 1 + 2 * (12 + 16384 // 32) + 256
    transfer = 3 * (24 + (16384 + 33280) // link)
    merge = 3 * waves * (32 + 129 * 3)
    division = 1024 * waves
    cycles = fixed + max(owners) + transfer + merge + division
    baseline = fast(n, 32, True, 32, rec, 2)["cycles"]
    return dict(
        n=n,
        workers_per_owner=workers,
        recurrence=rec,
        link=link,
        local=local,
        owners=owners,
        backing=8192 * n,
        internal=3 * (16384 + 33280),
        transfer=transfer,
        merge=merge,
        division=division,
        cycles=cycles,
        baseline=baseline,
        passes=100 * cycles <= 95 * baseline,
    )


def timing():
    rows = [service(*p) for p in product(LENGTHS, (8, 32), (1, 4), (32, 128))]
    result = {}
    for workers in (8, 32):
        selected = [
            x for x in rows if x["n"] > 4096 and x["workers_per_owner"] == workers
        ]
        require(len(selected) == 12, "coverage")
        result[str(workers)] = dict(
            passes=sum(x["passes"] for x in selected),
            worker_parity=sum(
                x["cycles"] * 4 * workers <= x["baseline"] * 32 for x in selected
            ),
        )
    return dict(rows=rows, summary=result)


def native(model):
    from gguf import GGUFReader
    from simulations.packed import SHA, sha

    frozen = read("long")
    require(sha(model) == frozen["model"] == SHA, "GGUF")
    ts = {t.name: t for t in GGUFReader(model).tensors}
    rows = []
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        exe, data, out = (
            folder / "shards.exe",
            folder / "qkv.bin",
            folder / "result.bin",
        )
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                exe,
            ],
            check=True,
        )
        for key, source in frozen["cases"].items():
            q, k, v, _ = projections(ts, source["ids"])
            with data.open("wb") as file:
                for i in range(len(k)):
                    file.write(k[i].tobytes())
                    file.write(v[i].tobytes())
                    if i + 1 in CHECKS:
                        file.write(q[i].tobytes())
            require(sha256(data.read_bytes()).hexdigest() == source["inputs"], "inputs")
            logs = subprocess.check_output([exe, data, out], text=True).splitlines()
            values = np.fromfile(out, "<f4").reshape(len(LENGTHS), 2, 4096)
            require(np.isfinite(values).all(), "output")
            for n, log, pair, r in zip(
                LENGTHS, logs, values, source["rows"][2:], strict=True
            ):
                parts = sizes(n)
                route = [
                    v
                    for i, length in enumerate(parts)
                    for v in (sum(parts[:i]), length)
                ]
                require(list(map(int, log.split())) == route, "ownership")
                ref = materialized(q[n - 1], k[:n], v[:n])
                require(
                    r["n"] == n
                    and digest(ref) == r["fp64"]
                    and digest(pair[0]) == r["near"]["sha"],
                    "reference",
                )
                rows.append(
                    dict(
                        name=key,
                        n=n,
                        route=route,
                        original=digest(pair[0]),
                        distributed=digest(pair[1]),
                        unequal=int((pair[0].view("u4") != pair[1].view("u4")).sum()),
                        differences=[
                            dict(
                                index=int(i),
                                original=int(pair[0].view("u4")[i]),
                                distributed=int(pair[1].view("u4")[i]),
                                absolute=abs(float(pair[0, i]) - float(pair[1, i])),
                                reference=float(ref[0, i]),
                            )
                            for i in np.flatnonzero(
                                pair[0].view("u4") != pair[1].view("u4")
                            )
                        ],
                        errors=errors(pair[1:], ref),
                    )
                )
    return rows


def audit(result):
    require(result["timing"] == timing(), "timing")
    originals = read("long")["cases"]
    rows = result["numeric"]
    require(len(rows) == 12, "coverage")
    for row, (name, n) in zip(
        rows, product(("periodic", "unique"), LENGTHS), strict=True
    ):
        require((row["name"], row["n"]) == (name, n), "point")
        parts = sizes(n)
        require(
            row["route"]
            == [x for i, count in enumerate(parts) for x in (sum(parts[:i]), count)],
            "owners",
        )
        baseline = originals[name]["rows"][CHECKS.index(n)]
        require(baseline["near"]["sha"] == row["original"], "native digest")
        diffs = row["differences"]
        require((row["distributed"] == row["original"]) == (not diffs), "bits")
        require(
            len(diffs) == row["unequal"] == len(set(x["index"] for x in diffs)),
            "word count",
        )
        for diff in diffs:
            a, b = np.array([diff["original"], diff["distributed"]], dtype="<u4").view(
                "<f4"
            )
            require(
                0 <= diff["index"] < 4096
                and 0 < abs(float(a) - float(b)) == diff["absolute"],
                "word delta",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        result = read("shards")
        audit(result)
        print(result["timing"]["summary"])
    else:
        print(
            json.dumps(
                dict(numeric=native(args.model), timing=timing()),
                indent=2,
                allow_nan=False,
            )
        )
