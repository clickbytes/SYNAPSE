"""Propagate the two FFN arithmetic schedules without sharing trajectory state."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys
import numpy as np
from simulations.accumulation import inner
from simulations.summation_probe import reduce_groups, _front
from simulations.layer_numeric import IDS, _decode, layer, reference
from simulations.discovery_numeric import TOL, ROOT, _error


def ff(residual, weights, order):
    if order not in ("forward", "balanced_balanced"):
        raise ValueError("unregistered order")

    def dot(x, key):
        groups = inner(x, weights["ffn_" + key], order)
        return reduce_groups(groups, "forward" if order == "forward" else "balanced")

    norm = (
        residual
        / np.sqrt(
            np.mean(residual * residual, axis=-1, keepdims=True) + np.float32(1e-6)
        )
        * weights["ffn_norm"]
    )
    front = _front(dot(norm, "gate"), dot(norm, "up"))
    return residual + dot(front["product"], "down")


def compare(states):
    outputs = {}
    for name, x in states.items():
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("invalid state")
        record = dict(
            sha256=sha256(
                x.astype("<f8" if name == "fp64" else "<f4", copy=False).tobytes()
            ).hexdigest()
        )
        for ref in ("fp32", "fp64"):
            if name != ref:
                record["vs_" + ref] = _error(x.astype("d"), states[ref].astype("d"))
        outputs[name] = record
    return outputs


def normalize(x, gain):
    return (
        x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + x.dtype.type(1e-6)) * gain
    )


def head(states, embedding, gain):
    from gguf import dequantize

    if len(embedding.data) != 151936:
        raise ValueError("vocabulary")
    inputs = {k: normalize(x[-1:], gain.astype(x.dtype)) for k, x in states.items()}
    out = {
        k: np.empty((1, len(embedding.data)), dtype=x.dtype) for k, x in states.items()
    }
    for i in range(0, len(embedding.data), 128):
        sl = slice(i, i + 128)
        w = dequantize(embedding.data[sl], embedding.tensor_type)
        for k, x in inputs.items():
            out[k][:, sl] = x @ w.astype(x.dtype, copy=False).T
    return out


def run(model):
    from gguf import GGUFReader, GGMLQuantizationType, dequantize
    from benchmarks.paired import sha

    receipt = json.loads((ROOT / "packed-smoke.json").read_text())
    if sha(model) != receipt["model"]:
        raise ValueError("model")
    ts = {t.name: t for t in GGUFReader(model).tensors}
    if "output.weight" in ts:
        raise ValueError("expected tied head")
    emb = ts["token_embd.weight"]
    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    states = {
        k: x.astype("d" if k == "fp64" else "f")
        for k in ("fp32", "fp64", "forward", "balanced_balanced")
    }
    records = []
    for i in range(36):
        weights, _ = _decode(ts, i)
        w = {k: v.astype("f") for k, v in weights.items()}
        decoded = {
            f"blk.{i}.{k}.weight": SimpleNamespace(
                data=v, tensor_type=GGMLQuantizationType.F32
            )
            for k, v in w.items()
        }
        gold = reference(ts, states["fp32"], i)
        check = reference(decoded, states["fp32"], i)
        for name, value in gold.items():
            np.testing.assert_array_equal(check[name].view("u4"), value.view("u4"))
        for method in ("forward", "balanced_balanced"):
            # Discard the auxiliary FFN computed by reference. Only attention feeds the modified FFN.
            r = reference(decoded, states[method], i)["residual"]
            states[method] = ff(r, w, method)
        states["fp64"] = layer(states["fp64"], weights, "rows")["output"]
        states["fp32"] = gold["output"]
        records.append(dict(index=i, outputs=compare(states)))
        if i in (0, 3, 11, 23, 35):
            print("completed", i + 1, flush=True, file=sys.stderr)
        del decoded, weights, w
    logits = head(states, emb, ts["output_norm.weight"].data)
    report = compare(logits)
    for k, x in logits.items():
        report[k]["top1"] = int(x.argmax())
        report[k]["top5"] = np.argsort(-x[0], kind="stable")[:5].tolist()
    return dict(
        model=receipt["model"],
        tokens=list(IDS),
        atol=TOL,
        rtol=TOL,
        exact_reference_layers=36,
        records=records,
        logits=report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(p.parse_args().model), indent=2, allow_nan=False))
