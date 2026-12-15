"""Run the registered matched matrix. One directory per immutable attempt."""

import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path("../q.gguf")
BIN = Path("../lm/bin")
EXE = BIN / "matched.exe"
REV = "9fcc40d3d4c42d8187e567243f840899985929e0"
SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
SPLIT = {
    "train": [128, 384, 640, 896, 1152, 1536],
    "validation": [256, 768, 1280],
    "test": [512, 1024, 1408],
}
FIELDS = "memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,utilization.gpu"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def fingerprint():
    src = "../synapse/llama-cpp-source"

    def git(*args):
        return sp.check_output(["git", "-C", src, *args], text=True).strip()

    require(
        git("rev-parse", "HEAD") == REV and not git("status", "--porcelain"), "source"
    )
    require(MODEL.stat().st_size == 2497280256 and sha(MODEL) == SHA, "model")
    files = [
        EXE,
        *sorted(BIN.glob("*.dll")),
        Path("benchmarks/matched.cpp"),
        Path("experiments/mission/protocol.md"),
        Path("experiments/mission/search/best.json"),
    ]
    return dict(
        model=SHA,
        size=MODEL.stat().st_size,
        revision=REV,
        project=sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        files={x.name: sha(x) for x in files},
    )


def check_cell(d, b, n, reps):
    log = (d / (b + ".log")).read_text(errors="replace")
    require("kv=f16/f16" in log and "layers=36" in log, "model metadata")
    vocab = int(re.search(r"vocab=(\d+) layers=36", log)[1])
    require(vocab == 151936, "vocabulary")
    if b == "gpu":
        require(
            "offloaded 37/37 layers to GPU" in log
            and all(
                re.search(r"CUDA0\s+" + x + r" buffer size\s*=\s*[1-9]", log)
                for x in ("model", "KV", "compute")
            ),
            "GPU placement",
        )
    else:
        require(
            "CPU KV buffer size" in log
            and "CPU compute buffer size" in log
            and not re.search(
                r"CUDA\d+\s+(model|KV|compute) buffer|offloaded [1-9]", log
            ),
            "CPU placement",
        )
    traces = re.findall(r"submitted (-?\d+) ([0-9 ]+)", log)
    trials = list(range(-1, reps))
    require([int(i) for i, _ in traces] == trials, "trace count")
    ids = [1000 + i % 997 for i in range(n + 32)]
    require(all(list(map(int, t.split())) == ids for _, t in traces), "token IDs")
    rows = list(map(json.loads, (d / (b + ".jsonl")).read_text().splitlines()))
    require([r["trial"] for r in rows] == trials, "trial count")
    for r in rows:
        t = np.array([r["prefill_ms"], *r["decode_ms"]])
        require(
            (r["backend"], r["context"]) == (b, n)
            and t.size == 33
            and np.isfinite(t).all()
            and (t > 0).all(),
            "timings",
        )
    return np.fromfile(d / (b + ".f32"), dtype="<f4").astype(float).reshape(2, vocab)


def check_pair(d, n, reps):
    a, b = [check_cell(d, x, n, reps) for x in ("cpu", "gpu")]
    errors = []
    for x, y in zip(a, b):
        require(np.isfinite([x, y]).all(), "nonfinite logits")
        delta = np.abs(x - y)
        errors.append(
            dict(
                rmse=float(np.sqrt(np.mean(delta**2))),
                maximum=float(delta.max()),
                cosine=float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y))),
                same_top=bool(x.argmax() == y.argmax()),
            )
        )
    return errors


def eligible(errors):
    return all(
        r["rmse"] <= 0.15 and r["maximum"] <= 2 and r["cosine"] >= 0.999 for r in errors
    )


SHORT = {
    "train": [128, 384, 640, 896],
    "validation": [256, 576, 768],
    "test": [320, 512, 832],
}


def check_bridge(root, first, second):
    for key in ("model", "revision", "size"):
        require(first[key] == second[key], "different model")
    for name, digest in first["files"].items():
        if name not in ("matched.exe", "matched.cpp"):
            require(second["files"][name] == digest, "different " + name)
    require(eligible(check_pair(root / "bridge/gate", 128, 0)), "bridge quality")
    for backend in ("cpu", "gpu"):
        require(
            sha(root / "gate" / (backend + ".f32"))
            == sha(root / "bridge/gate" / (backend + ".f32")),
            "endpoint changed",
        )


def run(root, stage):
    continuation = stage in ("short-validation", "short-test")
    require(stage in ("gate", *SPLIT) or continuation, "unknown stage")
    if continuation:
        import psutil

        stage = stage.split("-")[1]
        require((root / "fit.json").exists(), "fit first")
        if stage == "test":
            require((root / "validation.json").exists(), "validate first")
    root.mkdir(parents=True, exist_ok=True)
    identity = fingerprint()
    manifest = root / "identity.json"
    if continuation:
        old = json.loads(manifest.read_text())
        require(
            json.loads((root / "bridge/identity.json").read_text()) == identity,
            "rebuild mismatch",
        )
        check_bridge(root, old, identity)
        identity["registration"] = sha(Path("experiments/mission/short.md"))
        manifest = root / "corrected.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == identity, "changed identity")
    else:
        dump(manifest, identity)
    started = time.monotonic()
    prior = sum(
        json.loads(f.read_text())["seconds"]
        for f in root.glob("*/*.receipt")
        if not continuation
        or f.parent.name in {str(n) for n in SHORT["test"] + SHORT["validation"]}
    )
    if continuation:
        prior += sum(
            json.loads(f.read_text())["seconds"]
            for pattern in ("failed576/*.receipt", "bridge/gate/*.receipt")
            for f in root.glob(pattern)
        )
    deadline = started + 1800 - prior
    schedule = [("gate", 128, 0)] + [(s, n, 10) for s in SPLIT for n in SPLIT[s]]
    if continuation:
        schedule = [("skip", 0, 0)] + [
            (s, n, 5) for s in ("validation", "test") for n in SHORT[s]
        ]
    for i, (split, n, reps) in enumerate(schedule):
        if split != stage:
            continue
        if stage != "gate":
            require(eligible(check_pair(root / "gate", 128, 0)), "gate")
        d = root / ("gate" if not reps else str(n))
        d.mkdir(exist_ok=True)
        for b in ("cpu", "gpu") if i % 2 else ("gpu", "cpu"):
            existing = d / (b + ".receipt")
            if existing.exists():
                receipt = json.loads(existing.read_text())
                require(
                    receipt["returncode"] == 0
                    and all(sha(d / k) == v for k, v in receipt["hashes"].items()),
                    "receipt",
                )
                check_cell(d, b, n, reps)
                continue
            require(
                sum(p.stat().st_size for p in root.glob("*/*"))
                < (252 if continuation else 1020) * 2**20,
                "output cap",
            )
            idle = time.monotonic()
            ready = 0
            while ready < 3:
                tele = sp.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=" + FIELDS,
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).strip()
                values = tele.split(",")
                ram_ok = (
                    not continuation or psutil.virtual_memory().available >= 16 * 2**30
                )
                ready = (
                    ready + 1
                    if ram_ok and int(values[1]) >= 4608 and int(values[-1]) < 40
                    else 0
                )
                if ready < 3:
                    if not ready:
                        print("Waiting for display headroom", tele, flush=True)
                    require(
                        time.monotonic() - started < 6 * 3600, "availability timeout"
                    )
                    time.sleep(2 if ready else 15)
            deadline += time.monotonic() - idle
            cmd = [str(EXE), str(MODEL), b, str(n), str(reps), str(d / (b + ".f32"))]
            begin = time.monotonic()
            require(begin < deadline, "campaign budget")
            with (
                (d / (b + ".jsonl")).open("xb") as out,
                (d / (b + ".log")).open("xb") as log,
            ):
                result = sp.run(
                    cmd,
                    stdout=out,
                    stderr=log,
                    timeout=deadline - begin,
                    env=dict(
                        os.environ, CUDA_VISIBLE_DEVICES="0" if b == "gpu" else "-1"
                    ),
                )
            dump(
                d / (b + ".receipt"),
                dict(
                    seconds=time.monotonic() - begin,
                    cmd=cmd,
                    returncode=result.returncode,
                    telemetry=tele,
                    fields=FIELDS,
                    hashes={p.name: sha(p) for p in d.glob(b + ".*")},
                ),
            )
            require(not result.returncode, "process")
        errors = check_pair(d, n, reps)
        dump(d / "quality.json", errors)
        print(d, errors, flush=True)
        if not eligible(errors):
            if continuation:
                print("Excluded failed pair", n, flush=True)
            else:
                raise ValueError("quality failure")
    require(
        fingerprint() == {k: v for k, v in identity.items() if k != "registration"},
        "binary drift",
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
