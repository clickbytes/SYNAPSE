"""Discovery III Qwen3 layer replay with row and column projection owners.

Layer-major execution bounds host memory. Each organization feeds its own
outputs to the next layer and appends one KV position before each query.
Partitions are mathematical slices after decoding, not packed memory layouts.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from simulations.discovery_numeric import ROOT, TOL, _error
from simulations.golden import reference


IDS = (1000, 1001, 1002, 88)
OWNERS = 8
MATRICES = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)
GAINS = ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm")
PROBES = ("q", "k", "v", "attention", "residual", "gate", "up", "output")


def project(matrix, vector, mode):
    """Concatenate row outputs or add column-owner partials in owner order."""
    if mode == "rows":
        return np.concatenate([w @ vector for w in np.split(matrix, OWNERS)])
    if mode == "columns":
        result = np.zeros(matrix.shape[0], dtype=np.float64)
        for w, x in zip(
            np.split(matrix, OWNERS, axis=1), np.split(vector, OWNERS), strict=True
        ):
            result += w @ x
        return result
    raise ValueError("unknown projection mode")


def _norm(x, gain):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * gain


def _rotate(x, position):
    half = x.shape[1] // 2
    phase = position / np.power(1e6, np.arange(half) / half)
    a, b = np.split(x, 2, axis=1)
    c, s = np.cos(phase), np.sin(phase)
    return np.concatenate((a * c - b * s, a * s + b * c), axis=1)


def layer(x, weights, mode):
    """Execute one causal layer token by token with a fresh private cache."""
    width = weights["attn_q_norm"].size
    keys = np.empty((len(x), 8, width), dtype=np.float64)
    values = np.empty_like(keys)
    results = {name: [] for name in PROBES}
    for pos, token in enumerate(np.asarray(x, dtype=np.float64)):
        h = _norm(token, weights["attn_norm"])

        def head(name, count):
            z = project(weights[name], h, mode).reshape(count, width)
            return _rotate(_norm(z, weights[name + "_norm"]), pos)

        q = head("attn_q", 32)
        keys[pos] = head("attn_k", 8)
        values[pos] = project(weights["attn_v"], h, mode).reshape(8, width)
        attention = np.empty_like(q)
        for owner in range(8):
            group = slice(4 * owner, 4 * owner + 4)
            scores = q[group] @ keys[: pos + 1, owner].T / np.sqrt(width)
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            attention[group] = p @ values[: pos + 1, owner]
        residual = token + project(weights["attn_output"], attention.ravel(), mode)
        normalized = _norm(residual, weights["ffn_norm"])
        z = project(weights["ffn_gate"], normalized, mode)
        gate = z / (1 + np.exp(-z))
        up = project(weights["ffn_up"], normalized, mode)
        output = residual + project(weights["ffn_down"], up * gate, mode)
        probes = (q, keys[pos], values[pos], attention, residual, gate, up, output)
        for name, value in zip(PROBES, probes, strict=True):
            results[name].append(value.ravel())
    return {name: np.stack(rows) for name, rows in results.items()}


def _decode(tensors, index):
    """Decode one layer once for both FP64 paths. Report raw GGUF payload."""
    from gguf import dequantize

    weights = {}
    manifest = {}
    for name in MATRICES + GAINS:
        t = tensors[f"blk.{index}.{name}.weight"]
        kind = t.tensor_type.name
        block_bytes = {"Q4_K": 144, "Q6_K": 210, "F32": 4}[kind]
        block_values = 1 if kind == "F32" else 256
        shape = tuple(int(n) for n in reversed(t.shape))
        nbytes = int(t.n_bytes)
        if (
            (name in MATRICES) != (len(shape) == 2 and kind != "F32")
            or shape[-1] % block_values
            or int(np.prod(shape)) * block_bytes != nbytes * block_values
            or t.data.nbytes != nbytes
        ):
            raise ValueError(f"unexpected tensor layout for {name}")
        w = np.empty(shape, dtype=np.float64)
        if name in MATRICES:
            for start in range(0, shape[0], 128):
                rows = slice(start, start + 128)
                w[rows] = dequantize(t.data[rows], t.tensor_type)
        else:
            w[:] = t.data
        weights[name] = w
        manifest[name] = dict(
            shape=list(shape),
            format=kind,
            block_values=block_values,
            block_bytes=block_bytes,
            bytes=nbytes,
        )
    return weights, manifest


def compare(actual, expected):
    """Keep misses by probe and position so a failed gate remains auditable."""
    probes = {name: _error(actual[name], expected[name]) for name in PROBES}
    return dict(
        values=sum(p["values"] for p in probes.values()),
        misses=sum(p["misses"] for p in probes.values()),
        probes=probes,
    )


def run(model=Path("dist/q.gguf"), layers=4):
    from benchmarks.paired import sha
    from gguf import GGUFReader, dequantize

    if layers not in (1, 2, 4, 36):
        raise ValueError("unsupported depth")
    digest = sha(model)
    if digest != json.loads((ROOT / "packed-smoke.json").read_text())["model"]:
        raise ValueError("wrong Qwen model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    embedding = tensors["token_embd.weight"]
    gold = dequantize(embedding.data[list(IDS)], embedding.tensor_type)
    rows = gold.astype(np.float64)
    columns = rows.copy()
    records = []
    for index in range(layers):
        oracle = reference(tensors, gold, index)
        weights, manifest = _decode(tensors, index)
        row = layer(rows, weights, "rows")
        column = layer(columns, weights, "columns")
        del weights
        records.append(
            dict(
                layer=index,
                tensors=manifest,
                weight_bytes=sum(t["bytes"] for t in manifest.values()),
                matrix_bytes=sum(manifest[k]["bytes"] for k in MATRICES),
                kv_positions=list(range(1, len(IDS) + 1)),
                rows_vs_columns=compare(row, column),
                rows_vs_fp32=compare(row, oracle),
                columns_vs_fp32=compare(column, oracle),
            )
        )
        rows, columns, gold = row["output"], column["output"], oracle["output"]
    gates = ("rows_vs_columns", "rows_vs_fp32", "columns_vs_fp32")
    return dict(
        model=digest,
        tokens=list(IDS),
        layers=layers,
        owners=OWNERS,
        arithmetic="float64",
        reference="float32 full causal prefix",
        atol=TOL,
        rtol=TOL,
        misses={g: sum(r[g]["misses"] for r in records) for g in gates},
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    parser.add_argument("--layers", type=int, choices=(1, 2, 4, 36), default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.layers), indent=2, allow_nan=False))
