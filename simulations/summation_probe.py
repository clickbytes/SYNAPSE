"""Layer 35 FP32 projection partials and controlled summation orders."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulations.discovery_numeric import ROOT, TOL, _error
from simulations.golden import reference
from simulations.layer_numeric import IDS, _decode
from simulations.residual_probe import _fp32

ORDERS = ("forward", "reverse", "balanced", "fp64")


def digest(x):
    return sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()


def partials(x, matrix):
    """Round products before sequential FP32 additions inside each GGUF block."""
    m, n = matrix.shape
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != n or not n or n % 256:
        raise ValueError("expected FP32 inputs and complete 256-column groups")
    result = np.empty((n // 256, len(x), m), dtype=np.float32)
    for offset in range(0, m, 128):
        rows = slice(offset, offset + 128)
        products = x[:, None, :] * matrix[None, rows, :].astype(np.float32)
        groups = products.reshape(len(x), products.shape[1], n // 256, 256)
        np.cumsum(groups, axis=-1, dtype=np.float32, out=groups)
        result[:, :, rows] = groups[..., -1].transpose(2, 0, 1)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite partial")
    result.flags.writeable = False
    return result


def reduce_groups(groups, order):
    """Only the cross-group accumulator changes. Round its result back to FP32."""
    if order not in ORDERS or groups.dtype != np.float32 or len(groups) == 0:
        raise ValueError("invalid reduction")
    if order == "balanced":
        level = list(groups)
        while len(level) > 1:
            pairs = [a + b for a, b in zip(level[::2], level[1::2])]
            if len(level) % 2:
                pairs.append(level[-1])
            level = pairs
        return level[0]
    acc = np.zeros(
        groups.shape[1:], dtype=np.float64 if order == "fp64" else np.float32
    )
    for group in groups[::-1] if order == "reverse" else groups:
        acc += group
    return acc.astype(np.float32, copy=False)


def _front(z, up):
    gate = z * np.exp(-np.logaddexp(0, -z))
    return dict(gate_input=z, gate=gate, up=up, product=gate * up)


def _errors(actual, expected):
    return {
        key: _error(value.astype(np.float64), expected[key].astype(np.float64))
        for key, value in actual.items()
    }


def _different(a, b):
    if a.dtype != np.float32 or b.dtype != np.float32 or a.shape != b.shape:
        raise ValueError("expected matching FP32 arrays")
    bits = a.view(np.uint32) ^ b.view(np.uint32)
    return dict(
        changed_elements=int(np.count_nonzero(bits)),
        changed_by_position=np.count_nonzero(bits, axis=1).tolist(),
        changed_bits=int(
            np.unpackbits(np.ascontiguousarray(bits).view(np.uint8)).sum()
        ),
    )


def compare(base, weights):
    """Own-product probes use an end-to-end FP64 reference from the fixed norm.

    The common-product suffix instead uses the original FP32 gate-times-up
    tensor in every reduction and both references. The extra matched-input
    check isolates down-projection error on each order's own FP32 product.
    """
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in base.values()):
        raise ValueError("invalid reference")
    norm, residual = base["norm"], base["residual"]
    gate_w, up_w, down_w = (
        weights[name].astype(np.float64, copy=False)
        for name in ("ffn_gate", "ffn_up", "ffn_down")
    )
    norm64 = norm.astype(np.float64)
    gold = _front(norm64 @ gate_w.T, norm64 @ up_w.T)

    def suffix64(product):
        down = product.astype(np.float64) @ down_w.T
        return dict(down=down, output=residual.astype(np.float64) + down)

    gold.update(suffix64(gold["product"]))
    common64 = suffix64(base["product"])
    gate_parts = partials(norm, gate_w)
    up_parts = partials(norm, up_w)
    fixed_parts = partials(base["product"], down_w)
    records = {}
    first = {}
    for order in ORDERS:
        own = _front(reduce_groups(gate_parts, order), reduce_groups(up_parts, order))
        own_parts = partials(own["product"], down_w)

        def finish(groups):
            down = reduce_groups(groups, order)
            return dict(down=down, output=residual + down)

        own.update(finish(own_parts))
        common = finish(fixed_parts)
        if order == "forward":
            first = {"own": own, "common": common}

        def report(name, actual, target64):
            if any(not np.isfinite(v).all() for v in actual.values()):
                raise ValueError("nonfinite probe")
            return dict(
                vs_fp32=_errors(actual, base),
                vs_fp64=_errors(actual, target64),
                vs_forward={
                    k: _different(v, first[name][k]) for k, v in actual.items()
                },
            )

        records[order] = dict(
            own=report("own", own, gold),
            common=report("common", common, common64),
            own_down_partial_sha256=digest(own_parts),
            own_down_vs_matched_fp64=_errors(
                {"down": own["down"], "output": own["output"]}, suffix64(own["product"])
            ),
        )
    return dict(
        atol=TOL,
        rtol=TOL,
        block_columns=256,
        fp64_control="Forward FP64 sum of FP32 partials, cast to FP32 after each projection",
        common="Down and final add use the original FP32 product and residual",
        own="Each order computes its own product from the common FP32 norm",
        partial_sha256=dict(
            gate_input=digest(gate_parts),
            up=digest(up_parts),
            common_down=digest(fixed_parts),
        ),
        fp32_vs_fp64=_errors({k: base[k] for k in gold}, gold),
        common_fp32_vs_fp64=_errors({k: base[k] for k in common64}, common64),
        orders=records,
        changed_output_vs_forward={
            name: any(
                records[o][name]["vs_forward"]["output"]["changed_bits"] > 0
                for o in ("reverse", "balanced")
            )
            for name in ("own", "common")
        },
    )


def run(model=Path("dist/q.gguf")):
    from benchmarks.paired import sha
    from gguf import GGUFReader, dequantize

    model_sha = sha(model)
    if model_sha != json.loads((ROOT / "packed-smoke.json").read_text())["model"]:
        raise ValueError("wrong Qwen model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    emb = tensors["token_embd.weight"]
    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    for index in range(35):
        x = reference(tensors, x, index)["output"]
    ref = reference(tensors, x, 35)
    weights, _ = _decode(tensors, 35)
    base = _fp32(ref["residual"], weights)
    for key in ("gate", "up", "output"):
        np.testing.assert_array_equal(base[key].view("u4"), ref[key].view("u4"))
    return dict(
        model=model_sha,
        layer=35,
        tokens=list(IDS),
        input_sha256=digest(x),
        residual_sha256=digest(base["residual"]),
        norm_sha256=digest(base["norm"]),
        product_sha256=digest(base["product"]),
        fp32_replay_exact=["gate", "up", "output"],
        **compare(base, weights),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(parser.parse_args().model), indent=2, allow_nan=False))
