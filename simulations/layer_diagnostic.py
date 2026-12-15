"""Replay only the final FP64 layer from the FP32 reference prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from simulations.discovery_numeric import ROOT, TOL, _error
from simulations.golden import reference
from simulations.layer_numeric import IDS, _decode, layer


def diagnose(tensors, embeddings):
    """Keep earlier propagation identical across all three final-layer calls."""
    x = np.asarray(embeddings, dtype=np.float32)
    for index in range(35):
        x = reference(tensors, x, index)["output"]
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid common input")
    digest = sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()
    gold = reference(tensors, x, 35)
    weights, _ = _decode(tensors, 35)
    rows = layer(x.astype(np.float64), weights, "rows")
    columns = layer(x.astype(np.float64), weights, "columns")

    def gates(actual, expected):
        return {
            key: _error(actual[key], expected[key]) for key in ("residual", "output")
        }

    return dict(
        layer=35,
        input="FP32 reference output of layer 34",
        input_sha256=digest,
        input_shape=list(x.shape),
        atol=TOL,
        rtol=TOL,
        rows_vs_fp32=gates(rows, gold),
        columns_vs_fp32=gates(columns, gold),
        rows_vs_columns=gates(rows, columns),
    )


def run(model=Path("dist/q.gguf")):
    from benchmarks.paired import sha
    from gguf import GGUFReader, dequantize

    digest = sha(model)
    if digest != json.loads((ROOT / "packed-smoke.json").read_text())["model"]:
        raise ValueError("wrong Qwen model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    emb = tensors["token_embd.weight"]
    inputs = dequantize(emb.data[list(IDS)], emb.tensor_type)
    return dict(model=digest, tokens=list(IDS), **diagnose(tensors, inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(parser.parse_args().model), indent=2, allow_nan=False))
