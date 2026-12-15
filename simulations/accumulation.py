"""Layer 35 accumulation controls with separate selection and validation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulations.discovery_numeric import ROOT, TOL
from simulations.golden import reference
from simulations.layer_numeric import IDS, _decode
from simulations.residual_probe import _fp32
from simulations.summation_probe import _errors, _front, digest, partials, reduce_groups


DIRECTORY = ROOT.parent / "fanout"
TEST = (147, 6543, 83, 402)
CANDIDATES = (
    "sequential_balanced",
    "balanced_balanced",
    "inner64_balanced",
    "projection64",
)


def inner(x, matrix, method):
    """Form FP32 products before any promotion. Each block contains 256 columns."""
    if method in ("forward", "sequential_balanced"):
        return partials(x, matrix)
    if method not in ("balanced_balanced", "inner64_balanced") or x.dtype != np.float32:
        raise ValueError("invalid inner reduction")
    rows, cols = matrix.shape
    result = np.empty((cols // 256, len(x), rows), dtype=np.float32)
    for i in range(0, rows, 128):
        tile = slice(i, i + 128)
        p = x[:, None, :] * matrix[None, tile, :].astype(np.float32)
        blocks = p.reshape(len(x), p.shape[1], cols // 256, 256)
        if method == "inner64_balanced":
            sums = np.cumsum(blocks, axis=-1, dtype=np.float64)[..., -1]
        else:
            while blocks.shape[-1] > 1:
                blocks = blocks[..., ::2] + blocks[..., 1::2]
            sums = blocks[..., 0]
        result[:, :, tile] = sums.transpose(2, 0, 1)
    return result


def costs(weights, count, method):
    """Mathematical operations exclude zero initialization and conversion."""
    full = method in ("projection64", "full64")
    details = {}
    for name in ("gate", "up", "down"):
        rows, cols = weights["ffn_" + name].shape
        dots = count * rows
        groups = cols // 256
        details[name] = dict(
            dots=dots,
            columns=cols,
            multiplies=dots * cols,
            adds=dots * (cols - 1),
            inner_adds=None if full else dots * groups * 255,
            cross_adds=None if full else dots * (groups - 1),
            inner_depth=None if full else 8 if method == "balanced_balanced" else 255,
            cross_depth=None
            if full
            else groups - 1
            if method == "forward"
            else (groups - 1).bit_length(),
            full_depth_bounds=[(cols - 1).bit_length(), cols - 1] if full else None,
        )
    return dict(
        product_bits=64 if full else 32,
        accumulator_bits=64 if full or method == "inner64_balanced" else 32,
        stored_partial_bits=None if full else 32,
        projection_output_bits=64 if method == "full64" else 32,
        final_output_bits=32,
        projections=details,
        silu_elements=details["gate"]["dots"],
        gate_times_up=details["gate"]["dots"],
        residual_adds=details["down"]["dots"],
    )


def evaluate(base, weights, locked=None):
    if locked is not None and locked not in CANDIDATES:
        raise ValueError("invalid locked choice")
    norm, residual = base["norm"], base["residual"]
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in base.values()):
        raise ValueError("invalid FP32 reference")

    def compute(method):
        def dot(x, key):
            w = weights["ffn_" + key]
            if method in ("full64", "projection64"):
                y = (
                    x.astype(np.float64, copy=False)
                    @ w.astype(np.float64, copy=False).T
                )
                return y if method == "full64" else y.astype(np.float32)
            parts = inner(x, w, method)
            return reduce_groups(
                parts, "forward" if method == "forward" else "balanced"
            )

        v = _front(dot(norm, "gate"), dot(norm, "up"))
        v["down"] = dot(v["product"], "down")
        v["output"] = residual + v["down"]
        if any(not np.isfinite(a).all() for a in v.values()):
            raise ValueError("nonfinite projection")
        return v

    gold = compute("full64")
    methods = {}
    for name in ("forward", *(CANDIDATES if locked is None else (locked,)), "full64"):
        actual = (
            compute(name)
            if name != "full64"
            else dict(gold, output=gold["output"].astype(np.float32))
        )
        methods[name] = dict(
            vs_fp64=_errors(actual, gold),
            vs_fp32=_errors(actual, base),
            output_sha256=digest(actual["output"]),
            costs=costs(weights, len(norm), name),
        )
    return methods


def choose(methods):
    def key(name):
        out = methods[name]["vs_fp64"]["output"]
        return out["misses"], out["max_abs"], name

    return min(CANDIDATES, key=key)


def load_lock(raw, model):
    lock = json.loads(raw)
    if (
        lock["stage"] != "select"
        or lock["tokens"] != list(IDS)
        or lock["model"] != model
        or lock["chosen"] not in CANDIDATES
        or lock["chosen"] != choose(lock["methods"])
    ):
        raise ValueError("invalid training selection")
    return lock["chosen"]


def run(stage, model):
    from benchmarks.paired import sha
    from gguf import GGUFReader, dequantize

    model_sha = sha(model)
    if model_sha != json.loads((ROOT / "packed-smoke.json").read_text())["model"]:
        raise ValueError("wrong Qwen model")
    if stage == "validate":
        raw = (DIRECTORY / "selection.json").read_bytes()
        locked = load_lock(raw, model_sha)
        ids = TEST
    elif stage == "select":
        locked = None
        ids = IDS
    else:
        raise ValueError("invalid stage")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    emb = tensors["token_embd.weight"]
    x = dequantize(emb.data[list(ids)], emb.tensor_type)
    for index in range(35):
        x = reference(tensors, x, index)["output"]
    ref = reference(tensors, x, 35)
    weights, _ = _decode(tensors, 35)
    base = _fp32(ref["residual"], weights)
    for key in ("gate", "up", "output"):
        np.testing.assert_array_equal(base[key].view("u4"), ref[key].view("u4"))
    methods = evaluate(base, weights, locked)
    result = dict(
        stage=stage,
        model=model_sha,
        tokens=list(ids),
        layer=35,
        input_sha256=digest(x),
        residual_sha256=digest(base["residual"]),
        norm_sha256=digest(base["norm"]),
        product_sha256=digest(base["product"]),
        atol=TOL,
        rtol=TOL,
        methods=methods,
        accounting="Mathematical counts and add depths only. BLAS reduction order unspecified. No cycle estimates.",
        targets="Original FP32 and unrounded FP64 from the same FP32 norm and residual. Full64 rounds only output.",
    )
    if locked is None:
        old = json.loads((DIRECTORY / "numeric.json").read_text())
        for field in (
            "model",
            "tokens",
            "layer",
            "input_sha256",
            "residual_sha256",
            "norm_sha256",
            "product_sha256",
            "atol",
            "rtol",
        ):
            if old[field] != result[field]:
                raise ValueError(f"training mismatch: {field}")
        for order, name in (
            ("forward", "forward"),
            ("balanced", "sequential_balanced"),
        ):
            for target in ("vs_fp32", "vs_fp64"):
                if methods[name][target] != old["orders"][order]["own"][target]:
                    raise ValueError(f"training mismatch: {order} {target}")
        result.update(chosen=choose(methods), reproduced=["forward", "balanced"])
    else:
        result.update(
            chosen=locked,
            selection_sha256=sha256(raw).hexdigest(),
            strictly_fewer=methods[locked]["vs_fp64"]["output"]["misses"]
            < methods["forward"]["vs_fp64"]["output"]["misses"],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "validate"))
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.model), indent=2, allow_nan=False))
