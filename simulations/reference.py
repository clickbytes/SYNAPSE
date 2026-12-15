"""Companion R05â€“06 validation. From repo root run python -m simulations.reference ROOT STAGE."""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np
from benchmarks.paired import (
    SHORT as SPLIT,
    REV,
    SHA,
    check_pair,
    dump,
    eligible,
    require,
    sha,
)
from simulations.search import predict

BASE = Path("experiments/mission")


def work(n, phase):
    """Dense work and idealized bytes. Last output only in prefill."""
    pre = phase == "pp"
    tokens = n if pre else 32
    calls = math.ceil(n / 512) if pre else 32
    logits = 1 if pre else 32
    pairs = n * (n + 1) // 2 if pre else 32 * n + 528
    positions = sum(min(i + 512, n) for i in range(0, n, 512)) if pre else pairs
    # proxy: four fp16 activation store/reload pairs per layer
    return dict(
        body=7.2e9 * tokens,
        head=0.78e9 * logits,
        attention=589824 * pairs,
        weights=2250000000 * calls + 240000000 * logits,
        kv=147456 * (positions + tokens),
        activations=tokens * 36 * 2560 * 4 * 4,
        outputs=151936 * 4 * logits,
    )


def demand(n, phase):
    d = work(n, phase)
    return (
        sum(d[k] for k in ("body", "head", "attention")),
        sum(d[k] for k in ("weights", "kv", "activations", "outputs")),
    )


def read_pair(root, n, reps=10):
    d = root / (str(n) if reps else "gate")
    errors = check_pair(d, n, reps)
    recorded = json.loads((d / "quality.json").read_text())
    require(
        len(recorded) == 2 and eligible(errors) and eligible(recorded), "numerical gate"
    )
    for x, y in zip(errors, recorded):
        require(
            x.keys() == y.keys()
            and all(math.isclose(x[k], y[k], rel_tol=1e-12) for k in x),
            "quality drift",
        )
    errors = recorded
    for b in ("cpu", "gpu"):
        rec = json.loads((d / (b + ".receipt")).read_text())
        require(
            rec["returncode"] == 0 and rec["cmd"][2:5] == [b, str(n), str(reps)],
            "receipt",
        )
        for ext in ("jsonl", "log", "f32"):
            f = d / (b + "." + ext)
            require(rec["hashes"][f.name] == sha(f), "raw hash")
        if not reps:
            continue
        runs = list(map(json.loads, (d / (b + ".jsonl")).read_text().splitlines()))[1:]
        row = dict(
            context=n,
            backend=b,
            peak_mib=max(r["peak_bytes"] for r in runs) / 2**20,
            load_ms=runs[0]["load_ms"],
            rmse=max(x["rmse"] for x in errors),
            max_gap=max(x["maximum"] for x in errors),
            cosine=min(x["cosine"] for x in errors),
            same_top=all(x["same_top"] for x in errors),
            itl_ms=median(t for r in runs for t in r["decode_ms"]),
        )
        for phase, count, times in (
            ("pp", n, [r["prefill_ms"] for r in runs]),
            ("tg", 32, [sum(r["decode_ms"]) for r in runs]),
        ):
            flops, size = demand(n, phase)
            row[phase + "_ms"] = median(times)
            row[phase] = 1000 * count / median(times)
            row[phase + "_lo"] = 1000 * count / max(times)
            row[phase + "_hi"] = 1000 * count / min(times)
            row["ai_" + phase] = flops / size
            row[phase + "_mad_ms"] = median(abs(t - median(times)) for t in times)
        yield row


def fit(rows):
    model = {}
    for b in ("cpu", "gpu"):
        train = [r for r in rows if r["backend"] == b and r["split"] == "train"]
        require([r["context"] for r in train] == SPLIT["train"], "incomplete training")
        model[b] = dict(
            flops_ms=median(demand(r["context"], "pp")[0] / r["pp_ms"] for r in train),
            bytes_ms=median(demand(r["context"], "tg")[1] / r["tg_ms"] for r in train),
        )
    return model


def simulate(row, model):
    n = row["context"]
    p = model[row["backend"]]
    for phase, count in (("pp", n), ("tg", 32)):
        f, b = demand(n, phase)
        services = [f / p["flops_ms"], b / p["bytes_ms"]]
        ms = max(services)
        row[phase + "_services_ms"] = services
        row[phase + "_sim"] = 1000 * count / ms
        row[phase + "_residual_ms"] = ms - row[phase + "_ms"]
        row[phase + "_ape"] = 100 * abs(ms / row[phase + "_ms"] - 1)


def metrics(rows):
    for s in SPLIT:
        for b in ("cpu", "gpu"):
            for phase in ("pp", "tg"):
                group = [r for r in rows if (r["split"], r["backend"]) == (s, b)]
                if not group:
                    continue
                a = [r[phase + "_ape"] for r in group]
                p90 = float(np.percentile(a, 90))
                yield dict(
                    backend=b,
                    phase=phase,
                    split=s,
                    mape=median(a),
                    p90=p90,
                    maximum=max(a),
                    passed=median(a) <= 20 and p90 <= 35,
                    abs_ms=median(abs(r[phase + "_residual_ms"]) for r in group),
                )


def design(g, n):
    row = {"context": n}
    for prefix, factor in [("", 1), ("slow_", 0.70), ("fast_", 1.15)]:
        pp, tg = predict(g, n, factor)
        row[prefix + "pp"] = 1000 * n / pp
        row[prefix + "tg"] = 32000 / tg
    return row


def archived_registration(file):
    from zipfile import ZipFile
    with ZipFile(BASE/"as-run.zip") as archive:
        raw=archive.read(file.name)
    # Verify the original bytes and the reversible correction of
    # Windows mojibake in the display copy. No substantive substitutions.
    require(raw.decode("utf8").encode("cp1252").decode("utf8").replace("\r\n","\n")==file.read_text(encoding="utf8"),"registration differs")
    return hashlib.sha256(raw).hexdigest()


def evaluate(root, stage):
    require(stage in SPLIT, "unknown split")
    if stage != "train":
        require((root / "fit.json").is_file(), "freeze training coefficients first")
    if stage == "test":
        require((root / "validation.json").is_file(), "validate before test")
    ident = json.loads((root / "identity.json").read_text())
    require(ident["model"] == SHA and ident["revision"] == REV, "identity")
    for f in [
        Path("benchmarks/matched.cpp"),
        BASE / "protocol.md",
        BASE / "search/best.json",
    ]:
        # On this workstation the source files retained CRLF. Git enforces LF.
        variants = {
            sha(f),
            hashlib.sha256(
                f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            ).hexdigest(),
        }
        if f.name=="protocol.md":
            variants.add(archived_registration(f))
        if f.name == "matched.cpp" and b"n % 64 " in f.read_bytes():
            fixed = f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            variants = {
                hashlib.sha256(fixed.replace(b"n % 64 ", b"n % 128")).hexdigest()
            }
        require(ident["files"][f.name] in variants, "source")
    list(read_pair(root, 128, 0))
    rows = []
    excluded = []
    if stage != "train":
        continued = json.loads((root / "continuation.json").read_text())
        require(
            all(continued[k] == v for k, v in ident.items() if k != "project"),
            "build changed",
        )
        from benchmarks.paired import check_bridge

        corrected = json.loads((root / "corrected.json").read_text())
        bridge = json.loads((root / "bridge/identity.json").read_text())
        require(
            corrected == dict(bridge, registration=continued["registration"]),
            "corrected build",
        )
        require(
            bridge["files"]["matched.cpp"] == hashlib.sha256(fixed).hexdigest(),
            "guard source",
        )
        check_bridge(root, ident, bridge)
        list(read_pair(root / "bridge", 128, 0))
        reg = BASE / "short.md"
        require(
            continued["registration"]
            in (
                sha(reg), archived_registration(reg),
                hashlib.sha256(
                    reg.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                ).hexdigest(),
            ),
            "continuation",
        )
    for s, shapes in SPLIT.items():
        for n in shapes:
            reps = 10 if s == "train" else 5
            if s != "train" and not eligible(check_pair(root / str(n), n, reps)):
                excluded.append(n)
                continue
            rows.extend(dict(r, split=s) for r in read_pair(root, n, reps))
        if stage == s:
            break
    model = fit(rows)
    frozen = root / "fit.json"
    if stage == "train" and not frozen.exists():
        dump(frozen, model)
    require(model == json.loads(frozen.read_text()), "fit drift")
    for r in rows:
        simulate(r, model)
    g = json.loads((BASE / "search/best.json").read_text())
    errors = list(metrics(rows))
    result = dict(
        rows=rows,
        model=model,
        errors=errors,
        excluded=excluded,
        designs=[design(g, n) for n in sorted({r["context"] for r in rows})],
    )
    dump(root / (stage + ".json"), result)
    print(model)
    for e in errors:
        if e["split"] == stage:
            print(e)
    return result


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[2])
