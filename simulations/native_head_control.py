"""Cross-check the propagation FP32 trajectory against an archived packed execution."""

import argparse
import json
from pathlib import Path
import numpy as np
from simulations.propagation import head
from simulations.layer_numeric import reference, IDS
from simulations.discovery_numeric import ROOT, _error, TOL
from simulations.summation_probe import digest


def run(model, path):
    from gguf import GGUFReader, dequantize
    from benchmarks.paired import sha

    packed = json.loads((ROOT / "packed-smoke.json").read_text())
    source = json.loads((ROOT / "reuse/execution.json").read_text())
    if (
        sha(model) != packed["model"]
        or sha(path) != source["trace_sha256"]
        or packed["tokens"] != list(IDS)
        or packed["layers"] != 36
    ):
        raise ValueError("unmatched reference")
    native = np.fromfile(path, dtype="<f4").reshape(len(IDS), -1)[:, -151936:]
    if native.argmax(1).tolist() != packed["argmax"]:
        raise ValueError("trace layout")
    ts = {t.name: t for t in GGUFReader(model).tensors}
    emb = ts["token_embd.weight"]
    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    for i in range(36):
        x = reference(ts, x, i)["output"]
    logits = head({"fp32": x}, emb, ts["output_norm.weight"].data)["fp32"]
    return dict(
        model=packed["model"],
        tokens=list(IDS),
        trace=source["trace_sha256"],
        atol=TOL,
        rtol=TOL,
        fp32_logits_sha256=digest(logits),
        fp32_state_sha256=digest(x),
        native_top5=np.argsort(-native[-1], kind="stable")[:5].tolist(),
        native_vs_fp32=_error(native[-1:].astype("d"), logits.astype("d")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    p.add_argument("--trace", type=Path, default=Path("dist/reuse/trace.f32"))
    args = p.parse_args()
    print(json.dumps(run(args.model, args.trace), indent=2, allow_nan=False))
