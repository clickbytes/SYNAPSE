"""Compare fixed Qwen3 FFN reductions at every position on five isolated prompts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from simulations.accumulation import TEST, inner
from simulations.discovery_numeric import ROOT, TOL
from simulations.golden import reference
from simulations.layer_numeric import IDS, PROBES, _decode, layer
from simulations.propagation import normalize
from simulations.summation_probe import _front, reduce_groups


PROMPTS = dict(
    R=IDS, O=TEST, A=(104, 4097, 512, 9012), B=(104, 4097, 512, 777), C=(31,) * 4
)
FRESH = {"A": range(4), "B": (3,), "C": range(4)}
METHODS = ("fp32", "fp64", "forward", "balanced_balanced")
PAIRS = [(m, r) for m in METHODS for r in METHODS[:2] if m != r]
VOCAB = 151936


def digest(x):
    return sha256(x.astype(x.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()


def intervention(checkpoints, weights, order):
    """Retain the attention trajectory and replace all downstream FFN probes."""

    def dot(x, key):
        blocks = inner(x, weights["ffn_" + key], order)
        return reduce_groups(blocks, "forward" if order == "forward" else "balanced")

    r = checkpoints["residual"]
    h = normalize(r, weights["ffn_norm"])
    front = _front(dot(h, "gate"), dot(h, "up"))
    return dict(
        checkpoints,
        gate=front["gate"],
        up=front["up"],
        output=r + dot(front["product"], "down"),
    )


def errors(x, y):
    if x.shape != y.shape or x.ndim != 2 or not x.size:
        raise ValueError("invalid comparison shape")
    a, b = x.astype("d", copy=False), y.astype("d", copy=False)
    delta = np.abs(a - b)
    ok = np.isfinite(delta) & (delta <= TOL + TOL * np.abs(b))
    return [
        (~ok).sum(axis=1).tolist(),
        [float(v) if np.isfinite(v) else None for v in delta.max(axis=1)],
    ]


def exact(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def causality(report, stage, a, b):
    if a.keys() != b.keys() or set(a) != set(METHODS):
        raise ValueError("missing method")
    for method in METHODS:
        for key, x in a[method].items():
            y = b[method][key]
            if len(x) != 4 or x.shape != y.shape:
                raise ValueError("invalid prefix")
            report["checks"] += 1
            if not exact(x[:3], y[:3]):
                report["failures"].append(
                    [stage, method, key, [i for i in range(3) if not exact(x[i], y[i])]]
                )


def ranks(x):
    if not np.isfinite(x).all():
        return dict(top1=None, top5=[], margin=None)
    top = np.argsort(-x, kind="stable")[:5].tolist()
    return dict(top1=top[0], top5=top, margin=float(x[top[0]]) - float(x[top[1]]))


def summarize(logits):
    return dict(
        vocabulary=logits["fp32"].shape[1],
        rankings={m: [ranks(row) for row in x] for m, x in logits.items()},
        errors={m + "_vs_" + r: errors(logits[m], logits[r]) for m, r in PAIRS},
        bit_differences_vs_fp32={
            m: (logits[m].view("u4") != logits["fp32"].view("u4")).sum(axis=1).tolist()
            for m in METHODS[2:]
        },
        unequal_words_between_orders=(
            logits["forward"].view("u4") != logits["balanced_balanced"].view("u4")
        )
        .sum(axis=1)
        .tolist(),
        sha256={m: digest(x) for m, x in logits.items()},
    )


def aggregate(prompts, include):
    summaries = [
        (prompts[k]["logits"], i) for k, indices in include.items() for i in indices
    ]
    totals = {}
    for m, r in PAIRS:
        key = m + "_vs_" + r
        misses = sum(s["errors"][key][0][i] for s, i in summaries)
        maximum = [s["errors"][key][1][i] for s, i in summaries]
        mismatches = sum(
            s["rankings"][m][i]["top1"] is None
            or s["rankings"][m][i]["top1"] != s["rankings"][r][i]["top1"]
            for s, i in summaries
        )
        totals[key] = dict(
            misses=misses,
            max_abs=None if None in maximum else max(maximum),
            argmax_mismatches=mismatches,
        )
    return dict(
        positions=len(summaries),
        values=sum(s["vocabulary"] for s, _ in summaries),
        comparisons=totals,
        strictly_fewer=totals["balanced_balanced_vs_fp64"]["misses"]
        < totals["forward_vs_fp64"]["misses"],
    )


def heads(states, gain, tiles):
    """Dequantize each head tile once. Each GEMV retains the 0.4 batch shape."""
    inputs = {
        (p, m): normalize(x, gain.astype(x.dtype))
        for p, v in states.items()
        for m, x in v.items()
    }
    outputs = {
        p: {
            m: np.empty((len(x), len(tiles) * 128), dtype=x.dtype) for m, x in v.items()
        }
        for p, v in states.items()
    }
    for i in range(len(tiles)):
        w = tiles[i]
        wt = {d: w.astype(d, copy=False).T for d in ("f", "d")}
        for (p, m), x in inputs.items():
            for j in range(len(x)):
                outputs[p][m][j : j + 1, i * 128 : (i + 1) * 128] = (
                    x[j : j + 1] @ wt[x.dtype.char]
                )
    return outputs


def validate_archive(archive, model):
    if (
        archive["model"] != model
        or archive["tokens"] != list(IDS)
        or archive["atol"] != TOL
        or archive["rtol"] != TOL
    ):
        raise ValueError("incorrect archive")


def regression(report, label, actual, expected):
    report["sha256"][label] = {m: digest(actual[m]) for m in METHODS}
    for m in METHODS:
        if report["sha256"][label][m] != expected[m]["sha256"]:
            report["failures"].append([label, m])


def run(model, trace):
    from benchmarks.paired import sha
    from gguf import GGUFReader, GGMLQuantizationType, dequantize
    from simulations.packed import WIDTHS

    archive = ROOT.parent / "fanout"
    old = json.loads((archive / "stack.json").read_text())
    native = json.loads((archive / "native.json").read_text())
    model_sha = sha(model)
    for record in (old, native):
        validate_archive(record, model_sha)
    if len(old["records"]) != 36 or sha(trace) != native["trace"]:
        raise ValueError("incorrect stack or C++ trace")
    packed = np.fromfile(trace, dtype="<f4").reshape(4, sum(WIDTHS.values()) + VOCAB)
    native_logits = packed[:, -VOCAB:]
    ts = {t.name: t for t in GGUFReader(model).tensors}
    emb = ts["token_embd.weight"]
    if len(emb.data) != VOCAB or "output.weight" in ts:
        raise ValueError("expected tied vocabulary")
    states = {}
    prompts = {}
    for p, ids in PROMPTS.items():
        x = dequantize(emb.data[list(ids)], emb.tensor_type)
        states[p] = {m: x.astype("d" if m == "fp64" else "f") for m in METHODS}
        prompts[p] = dict(tokens=list(ids), layers=[])
    reg = dict(sha256={}, failures=[])
    causal = dict(checks=0, failures=[])
    native_check = dict(
        trace=native["trace"], rankings=[ranks(x) for x in native_logits]
    )
    for i in range(36):
        weights, _ = _decode(ts, i)
        w = {k: v.astype("f") for k, v in weights.items()}
        decoded = {
            f"blk.{i}.{k}.weight": SimpleNamespace(
                data=v, tensor_type=GGMLQuantizationType.F32
            )
            for k, v in w.items()
        }
        probes = {}
        for p, prior in states.items():
            current = dict(
                fp32=reference(decoded, prior["fp32"], i),
                fp64=layer(prior["fp64"], weights, "rows"),
            )
            for m in METHODS[2:]:
                current[m] = intervention(reference(decoded, prior[m], i), w, m)
            probes[p] = current
            prompts[p]["layers"].append(
                {
                    m + "_vs_" + r: [
                        errors(current[m][k], current[r][k]) for k in PROBES
                    ]
                    for m, r in PAIRS
                }
            )
            states[p] = {m: current[m]["output"] for m in METHODS}
        causality(causal, i, probes["A"], probes["B"])
        if i == 0:
            offset = 0
            native_check["layer0_vs_fp32"] = {}
            for key, width in WIDTHS.items():
                native_check["layer0_vs_fp32"][key] = errors(
                    packed[:, offset : offset + width], probes["R"]["fp32"][key]
                )
                offset += width
        if old["records"][i]["index"] != i:
            raise ValueError("invalid layer index")
        regression(reg, str(i), states["R"], old["records"][i]["outputs"])
        del weights, w, decoded
        if (i + 1) % 3 == 0:
            print("completed", i + 1, flush=True, file=sys.stderr)

    class Tiles:
        def __len__(self):
            return VOCAB // 128

        def __getitem__(self, i):
            return dequantize(emb.data[i * 128 : (i + 1) * 128], emb.tensor_type)

    logits = heads(states, ts["output_norm.weight"].data, Tiles())
    regression(
        reg, "last_logits", {m: x[-1:] for m, x in logits["R"].items()}, old["logits"]
    )
    causality(
        causal,
        "head",
        *({m: {"logits": x} for m, x in logits[p].items()} for p in ("A", "B")),
    )
    native_check["logits_vs_fp32"] = errors(native_logits, logits["R"]["fp32"])
    native_check["unequal_fp32_words"] = (
        (native_logits.view("u4") != logits["R"]["fp32"].view("u4"))
        .sum(axis=1)
        .tolist()
    )
    for p, x in logits.items():
        prompts[p]["logits"] = summarize(x)
        prompts[p]["summary"] = aggregate(prompts, {p: range(4)})
    native_check["argmax_mismatches"] = [
        i
        for i, (a, b) in enumerate(
            zip(
                native_check["rankings"],
                prompts["R"]["logits"]["rankings"]["fp32"],
                strict=True,
            )
        )
        if a["top1"] != b["top1"]
    ]
    return dict(
        model=model_sha,
        atol=TOL,
        rtol=TOL,
        probes=list(PROBES),
        layout="Layer list indexed from zero. Each comparison lists probes in order. Errors are [misses by position, max absolute error by position]. Bit differences count unequal FP32 words.",
        regression=reg,
        causality=causal,
        native=native_check,
        prompts=prompts,
        fresh_positions={p: list(v) for p, v in FRESH.items()},
        fresh=aggregate(prompts, FRESH),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    parser.add_argument("--trace", type=Path, default=Path("dist/reuse/trace.f32"))
    args = parser.parse_args()
    print(
        json.dumps(run(args.model, args.trace), separators=(",", ":"), allow_nan=False)
    )
