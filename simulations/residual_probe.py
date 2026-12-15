"""Layer 35 diagnostic with progressively longer FP32 feed-forward prefixes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulations.discovery_numeric import ROOT, TOL, _error
from simulations.golden import reference
from simulations.layer_numeric import IDS, _decode, _norm, layer, project


def _fp32(residual, weights):
    """Mirror golden.reference, retaining intermediates hidden by its public API."""

    def dot(x, name):
        w = weights[name]
        result = np.empty((len(x), len(w)), dtype=np.float32)
        for start in range(0, len(w), 128):
            part = slice(start, start + 128)
            result[:, part] = x @ w[part].astype(np.float32).T
        return result

    rms = np.sqrt(
        np.mean(residual * residual, axis=-1, keepdims=True) + np.float32(1e-6)
    )
    norm = residual / rms * weights["ffn_norm"].astype(np.float32)
    z = dot(norm, "ffn_gate")
    gate = z * np.exp(-np.logaddexp(0, -z))
    up = dot(norm, "ffn_up")
    product = gate * up
    down = dot(product, "ffn_down")
    return dict(
        residual=residual,
        norm=norm,
        gate_input=z,
        gate=gate,
        up=up,
        product=product,
        down=down,
        output=residual + down,
    )


def _fp64(residual, weights, mode):
    """Use the same per-position operations as the Discovery III owner replay."""

    def dot(x, name):
        return np.stack([project(weights[name], token, mode) for token in x])

    norm = _norm(residual, weights["ffn_norm"])
    z = dot(norm, "ffn_gate")
    gate = z / (1 + np.exp(-z))
    up = dot(norm, "ffn_up")
    product = gate * up
    down = dot(product, "ffn_down")
    return dict(
        residual=residual,
        norm=norm,
        gate_input=z,
        gate=gate,
        up=up,
        product=product,
        down=down,
        output=residual + down,
    )


def _errors(actual, expected):
    result = {}
    for key, x in actual.items():
        y = expected[key].astype(np.float64)
        result[key] = _error(x, y)
        if key == "output":
            result[key]["miss_indices"] = np.argwhere(
                ~np.isclose(x, y, atol=TOL, rtol=TOL)
            ).tolist()
    return result


def probe(tensors, x):
    """Compare final-layer paths with the same input and fixed FP32 cut points."""
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid common input")
    gold = reference(tensors, x, 35)
    weights, _ = _decode(tensors, 35)
    base = _fp32(gold["residual"], weights)
    if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in base.values()):
        raise ValueError("invalid FP32 replay")
    for name in ("gate", "up", "output"):
        np.testing.assert_array_equal(base[name].view("u4"), gold[name].view("u4"))
    fixed = {name: v.astype(np.float64) for name, v in base.items()}
    residual = fixed["residual"]
    report = {}
    for mode in ("rows", "columns"):
        original = layer(x.astype(np.float64), weights, mode)
        common_input = _fp64(original["residual"], weights, mode)
        for name in ("gate", "up", "output"):
            np.testing.assert_array_equal(
                common_input[name].view("u8"), original[name].view("u8")
            )
        common_residual = _fp64(residual, weights, mode)

        def dot(y, name):
            return np.stack([project(weights[name], token, mode) for token in y])

        def suffix(product):
            down = dot(product, "ffn_down")
            return dict(down=down, output=residual + down)

        z = dot(fixed["norm"], "ffn_gate")
        gate = z / (1 + np.exp(-z))
        up = dot(fixed["norm"], "ffn_up")
        product = gate * up
        fixed_norm = dict(
            gate_input=z, gate=gate, up=up, product=product, **suffix(product)
        )
        exact_product = fixed["gate"] * fixed["up"]
        report[mode] = {
            "common_input": _errors(common_input, fixed),
            "common_residual": _errors(common_residual, fixed),
            "common_norm": _errors(fixed_norm, fixed),
            "explore_gate_only": _errors(suffix(fixed["gate"] * up), fixed),
            "explore_up_only": _errors(suffix(gate * fixed["up"]), fixed),
            "common_gate_up": _errors(
                dict(product=exact_product, **suffix(exact_product)), fixed
            ),
            "common_product": _errors(suffix(fixed["product"]), fixed),
            "common_addends": _errors(dict(output=residual + fixed["down"]), fixed),
        }
    return dict(
        layer=35,
        input_sha256=sha256(x.astype("<f4", copy=False).tobytes()).hexdigest(),
        residual_sha256=sha256(
            base["residual"].astype("<f4", copy=False).tobytes()
        ).hexdigest(),
        atol=TOL,
        rtol=TOL,
        fp32_replay_exact=["gate", "up", "output"],
        reference="FP32",
        suffix="FP64",
        **report,
    )


def run(model=Path("dist/q.gguf")):
    from benchmarks.paired import sha
    from gguf import GGUFReader, dequantize

    digest = sha(model)
    if digest != json.loads((ROOT / "packed-smoke.json").read_text())["model"]:
        raise ValueError("wrong Qwen model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    emb = tensors["token_embd.weight"]
    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    for index in range(35):
        x = reference(tensors, x, index)["output"]
    return dict(model=digest, tokens=list(IDS), **probe(tensors, x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(parser.parse_args().model), indent=2, allow_nan=False))
