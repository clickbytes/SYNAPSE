"""Diagnostic decomposition. Proxies only, never added to fitted time."""

from benchmarks.paired import dump
from simulations.reference import BASE, work
import json


def components(n, phase):
    w = work(n, phase)
    count = n if phase == "pp" else 32
    rows = 1 if phase == "pp" else 32
    calls = (n + 511) // 512 if phase == "pp" else 32
    pairs = w["attention"] // 589824
    hidden = 2560
    kv = 1024
    q = 4096
    ffn = 9728
    layers = 36
    # Dense Q, K, V, output and SwiGLU gate, up and down projections.
    matrix = 2 * hidden * (2 * q + 2 * kv + 3 * ffn) * layers * count
    # Softmax proxy counts compare, subtract, exp, sum and scale as one
    # scalar operation each, ignoring triangular masking overhead.
    softmax = 5 * layers * 32 * pairs
    # RMS norm: square, reduction, scaling, multiplication by learned weight.
    norm = 4 * ((2 * hidden + q + kv) * layers * count + rows * hidden)
    weight_bytes = 2172248064 * calls + 319075840 * rows
    return dict(
        matrix_flop=matrix,
        output_flop=2 * rows * hidden * 151936,
        attention_flop=w["attention"],
        softmax_scalar_ops=softmax,
        norm_scalar_ops=norm,
        weight_bytes=weight_bytes,
        unpack_scalar_ops=2 * (3633315840 * calls + 388956160 * rows),
        kv_bytes=w["kv"],
        activation_bytes=w["activations"],
        embedding_bytes=count * 2100,
        logit_bytes=w["outputs"],
        sample_ops=0,
        synchronized_calls=calls,
    )


def main():
    data = json.loads((BASE / "summary.json").read_text())
    out = []
    for r in data["rows"]:
        for phase in ("pp", "tg"):
            n = r["context"]
            x = components(n, phase)
            m = data["model"][r["backend"]]
            service = {
                k: v / m["flops_ms"] for k, v in x.items() if k.endswith("_flop")
            }
            service.update(
                {k: v / m["bytes_ms"] for k, v in x.items() if k.endswith("_bytes")}
            )
            out.append(
                dict(
                    context=n,
                    backend=r["backend"],
                    phase=phase,
                    work=x,
                    isolated_proxy_ms=service,
                    classification="SPECULATIVE",
                )
            )
    dump(BASE / "operations.json", out)


if __name__ == "__main__":
    main()
