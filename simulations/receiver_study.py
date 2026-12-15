"""Isolate D-pin charging on two real activation streams. No clock or wire power."""

import json
from pathlib import Path
from hashlib import sha256
import argparse
from simulations.fanout import ROOT, service
from simulations.pin_load import parse, transitions
from simulations.beat_replay import replay
from simulations.summation_probe import IDS, reference, _decode, _fp32


def activation_streams(path, registration):
    from gguf import GGUFReader, dequantize
    from benchmarks.paired import sha

    if sha(path) != registration["model"] or list(IDS) != registration["tokens"]:
        raise ValueError("model or token mismatch")
    tensors = {t.name: t for t in GGUFReader(path).tensors}
    emb = tensors["token_embd.weight"]
    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    for i in range(35):
        x = reference(tensors, x, i)["output"]
    ref = reference(tensors, x, 35)
    weights, _ = _decode(tensors, 35)
    fields = _fp32(ref["residual"], weights)
    streams = {}
    for key in ("norm", "product"):
        data = fields[key].astype("<f4", copy=False).tobytes()
        if sha256(data).hexdigest() != registration[key + "_sha256"]:
            raise ValueError("activation mismatch")
        streams[key] = data
    return streams


def charge(data, lib, n, top, width, group):
    if top not in ("tree", "bus") or (top == "tree" and group != n):
        raise ValueError("unsupported route")
    r = replay(top, n, width, group, True, [data])
    ticks, hops, _, reserve = service(
        "pipeline" if top == "tree" else top, n, width, group, True, len(data)
    )
    if ticks != r["cycles"] or hops != r["byte_hops"] or r["peak_buffer"] > n * reserve:
        raise ArithmeticError("replay discrepancy")
    loads = n if top == "bus" else 1
    links = 1 if top == "bus" else n
    repeats = (n + group - 1) // group
    rise, fall = transitions(data, width, repeats)
    if (rise + fall) * links != r["toggles"]:
        raise ArithmeticError("toggle mismatch")
    c = loads * lib["pin_ff"]
    return dict(
        top=top,
        width=width,
        group=group,
        owners=n,
        **r,
        rising_links=links * rise,
        falling_links=links * fall,
        driven_ff=c,
        remaining_ff=lib["max_ff"] - c,
        receiver_pJ=links * rise * c * lib["volts"] ** 2 / 1000,
    )


def run(model, library):
    lib = parse(library)
    inputs = activation_streams(model, json.loads((ROOT / "numeric.json").read_text()))
    results = {}
    for key, data in inputs.items():
        rows = []
        for n in (4, 8):
            for g in (1, 2, n):
                rows.append(charge(data, lib, n, "bus", 64, g))
            for w in (64, 64 // n):
                rows.append(charge(data, lib, n, "tree", w, n))
        results[key] = dict(bytes=len(data), sha256=sha256(data).hexdigest(), rows=rows)
    return dict(library=lib, streams=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    p.add_argument("--liberty", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.model, args.liberty), allow_nan=False, indent=2))
