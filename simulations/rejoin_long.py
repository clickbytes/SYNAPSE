"""Layer-zero Qwen3 projections with streaming and materialized attention."""

from pathlib import Path
import tempfile
import argparse
import subprocess
from hashlib import sha256
import sys
import json
import numpy as np
from simulations.golden import reference
from simulations.all_positions import errors, digest
from simulations.discovery_numeric import TOL

CHECKS = (1, 4, 997, 998, 1152, 4097, 4098, 4099)


def tokens(periodic):
    return [1000 + (i % 997 if periodic else i) for i in range(CHECKS[-1])]


def repeated(ids):
    seen = {}
    for i, value in enumerate(ids, 1):
        if value in seen:
            return dict(first=seen[value], again=i, id=value)
        seen[value] = i
    return None


def projections(ts, ids):
    from gguf import dequantize

    def weight(k):
        return ts[f"blk.0.{k}.weight"]

    def rms(a, key):
        return (
            a
            / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + np.float32(1e-6))
            * weight(key).data
        )

    def decode(t):
        return dequantize(t.data, t.tensor_type)

    emb = ts["token_embd.weight"]
    x = dequantize(emb.data[ids], emb.tensor_type)
    inp = rms(x, "attn_norm")
    theta = np.arange(len(ids), dtype="f")[:, None, None] * np.power(
        np.float32(1e6), -np.arange(64, dtype="f") / 64
    )

    def rotate(name, heads):
        a = rms((inp @ decode(weight(name)).T).reshape(-1, heads, 128), name + "_norm")
        lft, rgt = np.split(a, 2, axis=-1)
        c, s = np.cos(theta), np.sin(theta)
        return np.concatenate([lft * c - rgt * s, rgt * c + lft * s], axis=-1)

    q = rotate("attn_q", 32)
    k = rotate("attn_k", 8)
    v = (inp @ decode(weight("attn_v")).T).reshape(-1, 8, 128)
    old = reference(ts, x[:4])
    arrays = dict(q=q, k=k, v=v)
    if any(
        a.dtype != np.dtype("<f4") or not np.isfinite(a).all() for a in arrays.values()
    ):
        raise ValueError("projection")
    return (
        q,
        k,
        v,
        {name: errors(a[:4].reshape(4, -1), old[name]) for name, a in arrays.items()},
    )


def materialized(q, k, v):
    if (
        k.shape != v.shape
        or not len(k)
        or k.shape[1:] != (8, 128)
        or q.shape != (32, 128)
    ):
        raise ValueError("shape")
    q = q.astype("d").reshape(8, 4, 128)
    logits = np.einsum("ghd,ngd->ghn", q, k.astype("d")) / np.sqrt(128.0)
    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    return np.einsum("ghn,ngd->ghd", prob, v.astype("d")).reshape(1, -1)


def check_traffic(n, near, row):
    expected = [n, 8192, n * 8192, 8192 + 16384 * near, 16384 if near else n * 8192]
    if row != expected:
        raise ValueError("traffic")


def sample(ts, ids, exe, folder):
    q, k, v, control = projections(ts, ids)
    data = folder / "inputs.bin"
    result = folder / "result.bin"
    with data.open("wb") as f:
        for i in range(len(ids)):
            f.write(k[i].tobytes())
            f.write(v[i].tobytes())
            if i + 1 in CHECKS:
                f.write(q[i].tobytes())
    traffic = subprocess.check_output([exe, data, result], text=True).splitlines()
    out = np.fromfile(result, "<f4").reshape(len(CHECKS), 2, 4096)
    if len(traffic) != 2 * len(CHECKS) or not np.isfinite(out).all():
        raise ValueError("output")
    rows = []
    for i, n in enumerate(CHECKS):
        ref = materialized(q[n - 1], k[:n], v[:n])
        row = dict(
            n=n,
            fp64=digest(ref),
            unequal=int(np.count_nonzero(out[i, 0].view("u4") != out[i, 1].view("u4"))),
        )
        for j, name in enumerate(("central", "near")):
            counters = list(map(int, traffic[2 * i + j].split()))
            check_traffic(n, j, counters)
            y = out[i, j : j + 1]
            row[name] = dict(traffic=counters, errors=errors(y, ref), sha=digest(y))
        rows.append(row)
    return dict(
        ids=ids,
        first_repeat=repeated(ids),
        token_sha=sha256(np.array(ids, dtype="<u4").tobytes()).hexdigest(),
        inputs=sha256(data.read_bytes()).hexdigest(),
        control=control,
        rows=rows,
    )


def run(model):
    from gguf import GGUFReader
    from simulations.packed import SHA, sha

    if sha(model) != SHA:
        raise ValueError("model digest")
    ts = {t.name: t for t in GGUFReader(model).tensors}
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        exe = folder / "online.exe"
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
        for label, raw in (
            ("short", b""),
            ("nan", np.full(1024, np.nan, dtype="<f4").tobytes()),
        ):
            path = folder / (label + ".bin")
            path.write_bytes(raw)
            if label == "nan":
                with path.open("ab") as f:
                    f.truncate(8192 * CHECKS[-1] + 16384 * len(CHECKS))
            test = subprocess.run([exe, path, folder / "junk.bin"], capture_output=True)
            reason = b"nonfinite FP32 word" if label == "nan" else b"invalid trace"
            if test.returncode != 1 or reason not in test.stderr:
                raise ValueError("negative control")
        cases = {}
        for name, period in (("periodic", True), ("unique", False)):
            cases[name] = sample(ts, tokens(period), exe, folder)
            print(name, cases[name]["first_repeat"], file=sys.stderr, flush=True)
    a, b = cases.values()
    return dict(
        model=SHA,
        tolerance=TOL,
        malformed_rejected=["short", "nan"],
        cases=cases,
        shared_prefix_mismatch=[
            x["n"]
            for x, y in zip(a["rows"], b["rows"], strict=True)
            if x["n"] <= 997
            and any(x[key]["sha"] != y[key]["sha"] for key in ("central", "near"))
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(p.parse_args().model), indent=2, allow_nan=False))
