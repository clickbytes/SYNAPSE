"""S3 out-of-sample comparison against the same frozen S2 coefficients."""

import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
from benchmarks.paired import (
    EXE,
    FIELDS,
    MODEL,
    check_cell,
    check_pair,
    dump,
    eligible,
    fingerprint,
    require,
    sha,
)
from simulations.reference import BASE, demand

TARGETS = (192, 448, 704)


def original(model, n, k):
    f, b = demand(n, k)
    return max(f / model["flops_ms"], b / model["bytes_ms"])


def observed(d, b):
    rows = list(map(json.loads, (d / (b + ".jsonl")).read_text().splitlines()))[1:]
    return {
        "pp": median(r["prefill_ms"] for r in rows),
        "tg": median(sum(r["decode_ms"]) for r in rows),
    }


def forecast(model, n, d, b):
    proxy = observed(d, b)
    return {
        k: [
            original(model, n, k),
            original(model, n, k) * proxy[k] / original(model, 384, k),
        ]
        for k in ("pp", "tg")
    }


def headroom(full):
    import psutil

    start = time.monotonic()
    ready = 0
    while True:
        tele = sp.check_output(
            ["nvidia-smi", "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        available = psutil.virtual_memory().available
        free = int(tele.split(",")[1])
        ok = available >= 16 * 2**30 and free >= 4608
        if not full:
            require(ok, "headroom changed after control")
            return tele
        ready = ready + 1 if ok and int(tele.split(",")[-1]) < 40 else 0
        if ready == 3:
            return tele
        require(time.monotonic() - start < 1800, "headroom timeout")
        time.sleep(2 if ready else 10)


def collect(root):
    root.mkdir()
    ident = fingerprint()
    require(
        ident["files"]
        == json.loads(Path("../campaign/corrected.json").read_text())["files"],
        "S2 identity",
    )
    dump(root / "identity.json", ident)
    fit = json.loads((BASE / "fit.json").read_text())
    left = 1800.0
    for index, n in enumerate(TARGETS):
        d = root / str(n)
        d.mkdir()
        c = d / "control"
        c.mkdir()
        for b in ("gpu", "cpu") if index % 2 else ("cpu", "gpu"):
            for dest, length, reps in ((c, 384, 3), (d, n, 5)):
                require(
                    left > 0
                    and sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
                    < 252 * 2**20,
                    "budget",
                )
                tele = headroom(dest == c)
                cmd = [
                    str(EXE),
                    str(MODEL),
                    b,
                    str(length),
                    str(reps),
                    str(dest / (b + ".f32")),
                ]
                start = time.monotonic()
                with (
                    (dest / (b + ".jsonl")).open("xb") as out,
                    (dest / (b + ".log")).open("xb") as log,
                ):
                    p = sp.run(
                        cmd,
                        stdout=out,
                        stderr=log,
                        timeout=left,
                        env=dict(
                            os.environ, CUDA_VISIBLE_DEVICES="0" if b == "gpu" else "-1"
                        ),
                    )
                seconds = time.monotonic() - start
                left -= seconds
                dump(
                    dest / (b + ".receipt"),
                    dict(
                        seconds=seconds,
                        cmd=cmd,
                        telemetry=tele,
                        returncode=p.returncode,
                        hashes={f.name: sha(f) for f in dest.glob(b + ".*")},
                    ),
                )
                require(p.returncode == 0, "process")
                check_cell(dest, b, length, reps)
                if dest == c:
                    dump(d / ("forecast-" + b + ".json"), forecast(fit[b], n, c, b))
                print(n, length, b, seconds, flush=True)
    require(fingerprint() == ident, "binary drift")


def audit(root):
    current = json.loads((root / "identity.json").read_text())
    reference = json.loads((BASE / "quality.json").read_text())["builds"]["corrected"]
    for field in ("model", "files", "revision", "size"):
        require(current[field] == reference[field], "S3 build changed")
    missing = []
    fit = json.loads((BASE / "fit.json").read_text())
    rows = []
    excluded = []
    quality = {}
    for n in TARGETS:
        d = root / str(n)
        c = d / "control"
        checks = []
        if not all(
            (path / (b + ".receipt")).exists()
            for b in ("cpu", "gpu")
            for path in (d, c)
        ):
            missing.append(n)
            continue
        for folder, length, reps in ((c, 384, 3), (d, n, 5)):
            for b in ("cpu", "gpu"):
                r = json.loads((folder / (b + ".receipt")).read_text())
                require(
                    r["returncode"] == 0
                    and r["cmd"][2:5] == [b, str(length), str(reps)],
                    "receipt",
                )
                for ext in (".jsonl", ".log", ".f32"):
                    require(sha(folder / (b + ext)) == r["hashes"][b + ext], "raw hash")
            checks.extend(check_pair(folder, length, reps))
        quality[str(n)] = checks
        if not eligible(checks):
            excluded.append(n)
        for b in ("cpu", "gpu"):
            pred = forecast(fit[b], n, c, b)
            require(
                pred == json.loads((d / ("forecast-" + b + ".json")).read_text()),
                "forecast drift",
            )
            if n in excluded:
                continue
            for k, t in observed(d, b).items():
                a, v = pred[k]
                rows.append(
                    dict(
                        context=n,
                        backend=b,
                        phase=k,
                        observed=t,
                        original=a,
                        corrected=v,
                        original_error=100 * abs(a / t - 1),
                        corrected_error=100 * abs(v / t - 1),
                    )
                )
    stats = []
    if rows:
        for b in ("cpu", "gpu"):
            for k in ("pp", "tg"):
                g = [r for r in rows if r["backend"] == b and r["phase"] == k]
                for name in ("original", "corrected"):
                    e = [r[name + "_error"] for r in g]
                    stats.append(
                        dict(
                            backend=b,
                            phase=k,
                            model=name,
                            median=median(e),
                            p90=float(np.percentile(e, 90)),
                        )
                    )
    complete = len(rows) == 4 * len(TARGETS)
    return dict(
        missing=missing,
        passed=all(
            e["median"] <= 20 and e["p90"] <= 35
            for e in stats
            if e["model"] == "corrected"
        )
        if complete
        else None,
        improved=median(r["corrected_error"] for r in rows)
        < median(r["original_error"] for r in rows)
        if complete
        else None,
        rows=rows,
        excluded=excluded,
        quality=quality,
        stats=stats,
        pooled={
            name: median(r[name + "_error"] for r in rows)
            for name in ("original", "corrected")
        }
        if rows
        else {},
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--collect" in sys.argv:
        collect(root)
    result = audit(root)
    dump(BASE / "control.json", result)
    print(result["stats"], result["pooled"], result["excluded"])
