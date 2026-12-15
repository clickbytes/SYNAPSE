"""Discovery II mathematical check for Qwen3 layer-zero attention and projection.

The four private requests are snapshots of successive prefixes of one trace.
All arithmetic after dequantization uses FP64. No latency or traffic is inferred.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "experiments/phase2"
TOL = 2e-5


def central(q, k, v):
    """Full causal attention with explicit replication of each KV head."""
    keys = np.repeat(k, 4, axis=1)
    values = np.repeat(v, 4, axis=1)
    scores = np.einsum("ihd,jhd->ijh", q, keys) / np.sqrt(q.shape[2])
    scores[np.triu_indices(len(q), 1)] = -np.inf
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return np.einsum("ijh,jhd->ihd", probs, values).reshape(len(q), -1)


def _groups(requests):
    """One owner sees one private KV head per request and four query heads."""
    for owner in range(8):
        rows = []
        for query, keys, values in requests:
            group = query[4 * owner : 4 * (owner + 1)]
            scores = group @ keys[:, owner].T / np.sqrt(group.shape[-1])
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            rows.append((probs @ values[:, owner]).ravel())
        yield np.stack(rows)


def _error(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("incomplete comparison")
    delta = np.abs(actual - expected)
    finite = np.isfinite(actual) & np.isfinite(expected)
    ok = finite & (delta <= TOL + TOL * np.abs(expected))
    return dict(
        values=int(ok.size),
        max_abs=float(delta.max()) if finite.all() else None,
        misses=int((~ok).sum()),
        misses_by_position=(~ok).sum(axis=1).tolist(),
    )


def compare(q, k, v, archived, weights):
    """Compare all positions. The caller retains and gates numerical misses."""
    q, k, v, archived, weights = (
        np.asarray(a, dtype=np.float64) for a in (q, k, v, archived, weights)
    )
    if (
        q.ndim != 3
        or not q.size
        or q.shape[1] != 32
        or k.shape != (len(q), 8, q.shape[2])
        or v.shape != k.shape
        or archived.shape != (len(q), 32 * q.shape[2])
        or weights.ndim != 2
        or not weights.size
        or weights.shape[0] % 64
        or weights.shape[1] != archived.shape[1]
    ):
        raise ValueError("unexpected projection or attention geometry")

    attention = central(q, k, v)
    target = attention @ weights.T
    requests = [
        (query.copy(), k[:i].copy(), v[:i].copy()) for i, query in enumerate(q, 1)
    ]
    gathered = np.concatenate(list(_groups(requests)), axis=1)
    errors = {
        "central_vs_archive": _error(attention, archived),
        "kv_heads_vs_archive": _error(gathered, archived),
        "kv_heads_vs_central": _error(gathered, attention),
        "kv_heads": _error(gathered @ weights.T, target),
    }

    # Each row owner produces a disjoint output slice.
    rows = [gathered @ shard.T for shard in np.split(weights, 8)]
    errors["row_shards"] = _error(np.concatenate(rows, axis=1), target)

    # Reuse a single 64-row tile across all independent request snapshots.
    shared = np.empty_like(target)
    for start in range(0, weights.shape[0], 64):
        tile = weights[start : start + 64]
        for i, x in enumerate(gathered):
            shared[i, start : start + 64] = tile @ x
    errors["shared_tiles"] = _error(shared, target)

    columns = np.split(weights, 8, axis=1)
    partials = [
        x @ w.T for x, w in zip(np.split(gathered, 8, axis=1), columns, strict=True)
    ]
    errors["column_partials"] = _error(np.sum(partials, axis=0), target)

    # Produce and project one KV group before requesting the next.
    streamed = np.zeros_like(target)
    for x, w in zip(_groups(requests), columns, strict=True):
        streamed += x @ w.T
    errors["streaming"] = _error(streamed, target)
    return dict(
        dtype="float64",
        atol=TOL,
        rtol=TOL,
        coverage=dict(
            positions=len(q),
            private_prefix_lengths=list(range(1, len(q) + 1)),
            query_heads=32,
            kv_owners=8,
            head_width=q.shape[2],
            projection_shape=list(weights.shape),
            row_owners=8,
            shared_tiles=weights.shape[0] // 64,
            tile_rows=64,
            partial_columns=weights.shape[1] // 8,
            streaming_groups=8,
        ),
        errors=errors,
    )


def run(trace: Path, model: Path):
    """Load pinned P1 probes and Q4_K output weights without modifying evidence."""
    from benchmarks.paired import sha

    data = trace.read_bytes()
    digest = sha256(data).hexdigest()
    if (
        digest
        != json.loads((ROOT / "online-execution.json").read_text())["trace_sha256"]
    ):
        raise ValueError("wrong Qwen trace")
    expected = json.loads((ROOT / "packed-smoke.json").read_text())
    if sha(model) != expected["model"]:
        raise ValueError("wrong Qwen model")
    from gguf import GGUFReader, dequantize

    name = "blk.0.attn_output.weight"
    (tensor,) = (t for t in GGUFReader(model).tensors if t.name == name)
    if tensor.tensor_type.name != "Q4_K" or tensor.data.shape != (2560, 16 * 144):
        raise ValueError("unexpected packed projection")
    weights = dequantize(tensor.data, tensor.tensor_type)
    # P1 memory_check layout: Q, K, V, then attention before projection.
    probes = np.frombuffer(data, dtype="<f4").reshape(4, -1)[:, :10240]
    q, k, v, archived = np.split(probes, [4096, 5120, 6144], axis=1)
    result = compare(
        q.reshape(4, 32, 128),
        k.reshape(4, 8, 128),
        v.reshape(4, 8, 128),
        archived,
        weights,
    )
    return dict(
        trace_sha256=digest,
        model=expected["model"],
        tokens=expected["tokens"],
        tensor=name,
        **result,
    )
