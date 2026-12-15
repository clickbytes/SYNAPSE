"""Verify first-layer Qwen FFN row arithmetic on the native wave engine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from simulations.discovery_numeric import ROOT
from simulations.golden import reference
from simulations.layer_numeric import IDS
from simulations.stack_study import build, wave


ORGANIZATIONS = ("single", "parity", "dual")
LENGTHS = {"gate": 2560, "up": 2560, "down": 9728}
CONFIG = (16, 224, 2, 2, 4)


def reduce_last(x, balanced):
    """Reduce from the first value, preserving signed zeros and odd tails."""
    if not balanced:
        return np.add.accumulate(x, axis=-1, dtype=np.float32)[..., -1]
    while x.shape[-1] > 1:
        pairs = x[..., :-1:2] + x[..., 1::2]
        if x.shape[-1] % 2:
            pairs = np.concatenate((pairs, x[..., -1:]), axis=-1)
        x = pairs
    return x[..., 0]


def expected(data, balanced):
    """Independent two-level FP32 contraction on all 16 rows at once."""
    if (
        data.ndim != 2
        or data.shape[0] != 17
        or data.shape[1] not in LENGTHS.values()
        or data.dtype != np.dtype("<f4")
        or not data.flags.c_contiguous
        or not np.isfinite(data).all()
    ):
        raise ValueError("invalid wave operand layout")
    products = np.multiply(data[0], data[1:], dtype=np.float32)
    partials = reduce_last(products.reshape(16, -1, 256), balanced)
    return reduce_last(partials, balanced).view("<u4").tolist()


def operands(tensors, emb):
    from gguf import dequantize

    x = dequantize(emb.data[list(IDS)], emb.tensor_type)
    ref = reference(tensors, x, 0)
    r = ref["residual"]
    gain = tensors["blk.0.ffn_norm.weight"].data
    norm = r / np.sqrt(np.mean(r * r, axis=-1, keepdims=True) + np.float32(1e-6)) * gain
    product = ref["gate"] * ref["up"]
    for key, length in LENGTHS.items():
        tensor = tensors[f"blk.0.ffn_{key}.weight"]
        rows = dequantize(tensor.data[:16], tensor.tensor_type)
        inputs = product if key == "down" else norm
        if (
            inputs.shape != (len(IDS), length)
            or rows.shape != (16, length)
            or inputs.dtype != np.float32
            or rows.dtype != np.float32
        ):
            raise ValueError("invalid FFN shape or precision")
        for position, vector in enumerate(inputs):
            yield (
                key,
                position,
                np.ascontiguousarray(np.vstack((vector, rows)), dtype="<f4"),
            )


def comparison(real, synthetic, want):
    bits = real.get("bits", [])
    mismatches = [i for i, (a, b) in enumerate(zip(bits, want)) if a != b]
    real_hash = real.get("trace_sha256")
    synth_hash = synthetic.get("trace_sha256")
    return dict(
        legal=real["legal"],
        bits=bits,
        missing=max(0, len(want) - len(bits)),
        extra=max(0, len(bits) - len(want)),
        unequal_rows=mismatches,
        unequal_bits=sum((a ^ b).bit_count() for a, b in zip(bits, want)),
        trace_sha256=real_hash,
        synthetic_trace_sha256=synth_hash,
        same_trace=bool(
            real["legal"]
            and synthetic["legal"]
            and real_hash
            and real_hash == synth_hash
        ),
        cycles=real.get("cycles"),
    )


def study(exe, inputs):
    rows = []
    fixtures = {}
    seen = set()
    for key, position, data in inputs:
        if (key, position) in seen or data.shape != (17, LENGTHS[key]):
            raise ValueError("duplicate or malformed tile")
        seen.add((key, position))
        length = LENGTHS[key]
        source_hash = sha256(data.tobytes()).hexdigest()
        for balanced in (False, True):
            want = expected(data, balanced)
            for org in ORGANIZATIONS:
                setting = (length, balanced, org)
                if setting not in fixtures:
                    fixtures[setting] = wave(
                        exe, length, balanced, *CONFIG, organization=org
                    )
                real = wave(
                    exe, length, balanced, *CONFIG, organization=org, operands=data
                )
                rows.append(
                    dict(
                        projection=key,
                        position=position,
                        balanced=balanced,
                        organization=org,
                        length=length,
                        operands_sha256=source_hash,
                        expected_bits=want,
                        **comparison(real, fixtures[setting], want),
                    )
                )
    if seen != {(k, p) for k in LENGTHS for p in range(len(IDS))}:
        raise ValueError("incomplete tile set")
    missing = sum(r["missing"] for r in rows)
    extra = sum(r["extra"] for r in rows)
    unequal = sum(len(r["unequal_rows"]) for r in rows)
    illegal = sum(not r["legal"] for r in rows)
    return dict(
        layer=0,
        tokens=list(IDS),
        contexts=CONFIG[0],
        words=CONFIG[1],
        issue=CONFIG[2],
        multiplier=CONFIG[3],
        adder=CONFIG[4],
        synthetic_waves=len(fixtures),
        real_waves=len(rows),
        expected_words=16 * len(rows),
        missing_words=missing,
        extra_words=extra,
        unequal_words=unequal,
        unequal_bits=sum(r["unequal_bits"] for r in rows),
        illegal_waves=illegal,
        all_words_match=(missing + extra + unequal + illegal == 0),
        trace_mismatches=sum(not r["same_trace"] for r in rows),
        rows=rows,
    )


def run(model):
    from benchmarks.paired import sha
    from gguf import GGUFReader

    receipt = json.loads((ROOT / "packed-smoke.json").read_text())
    model_sha = sha(model)
    if model_sha != receipt["model"] or list(IDS) != receipt["tokens"]:
        raise ValueError("wrong GGUF or token sequence")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    with TemporaryDirectory() as tmp:
        exe = build(Path(tmp))
        return dict(
            model=model_sha,
            **study(exe, operands(tensors, tensors["token_embd.weight"])),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(parser.parse_args().model), indent=2, allow_nan=False))
