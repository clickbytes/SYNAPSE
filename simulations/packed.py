"""P1 offline Qwen3 compiler and incremental execution harness."""

from pathlib import Path
import argparse
import json
import struct
import subprocess
import tempfile
import numpy as np
from gguf import GGUFReader, dequantize
from benchmarks.paired import SHA, sha
from simulations.golden import reference

OPS = "HALT EMBED MATVEC NORM ROPE KV_WRITE ATTENTION ADD MUL SILU TRACE".split()
WIDTHS = dict(
    q=4096,
    k=1024,
    v=1024,
    attention=4096,
    residual=2560,
    gate=9728,
    up=9728,
    output=2560,
)


def compile_program(tensors, layers):
    if not 1 <= layers <= 36:
        raise ValueError("layers")
    ids = {k: i for i, k in enumerate(tensors)}
    instructions = []

    def emit(op, d=0, a=0, b=0, arg=0):
        instructions.append((op, d, a, b, arg))

    emit("EMBED", 0, arg=ids["token_embd.weight"])
    for i in range(layers):

        def w(name):
            return ids[f"blk.{i}.{name}.weight"]

        def capture(reg):
            if i == 0:
                emit("TRACE", 0, reg)

        emit("NORM", 1, 0, 0, w("attn_norm"))
        for reg, key in enumerate(("q", "k", "v"), 2):
            emit("MATVEC", reg, 1, 0, w("attn_" + key))
            if key != "v":
                emit("NORM", reg, reg, 0, w("attn_" + key + "_norm"))
                emit("ROPE", reg, reg)
            capture(reg)
        emit("KV_WRITE", 0, 3, 4, i)
        emit("ATTENTION", 5, 2, 0, i)
        capture(5)
        emit("MATVEC", 6, 5, 0, w("attn_output"))
        emit("ADD", 0, 0, 6)
        capture(0)
        emit("NORM", 1, 0, 0, w("ffn_norm"))
        emit("MATVEC", 7, 1, 0, w("ffn_gate"))
        emit("SILU", 7, 7)
        capture(7)
        emit("MATVEC", 8, 1, 0, w("ffn_up"))
        capture(8)
        emit("MUL", 7, 7, 8)
        emit("MATVEC", 9, 7, 0, w("ffn_down"))
        emit("ADD", 0, 0, 9)
        capture(0)
    if layers == 36:
        emit("NORM", 1, 0, 0, ids["output_norm.weight"])
        emit("MATVEC", 2, 1, 0, ids["token_embd.weight"])
        emit("TRACE", 0, 2)
    emit("HALT")
    return b"P\1" + b"".join(
        struct.pack("<BBBBH", OPS.index(op), *args) for op, *args in instructions
    ), instructions


def execute(
    model,
    tensors,
    tokens,
    layers,
    folder,
    receipt=None,
    *,
    group=1,
    contexts=1,
    split=0,
    streaming=False,
    half=False,
    placement=None,
    tree=False,
    rotate=0,
    audit_rows=False,
):
    if (
        rotate not in (0, 4, 8)
        or (rotate and (not tree or group != 1))
        or (audit_rows and not rotate)
    ):
        raise ValueError("rotation requires ungrouped tree mode")
    if contexts not in (1, group) or not 1 <= group <= 128 or len(tokens) % contexts:
        raise ValueError("invalid batch")
    if placement and (
        half or streaming or placement not in ("central", "nearby", "pinned")
    ):
        raise ValueError("incompatible KV placement")
    if (placement or half or streaming or group != 1) and receipt is None:
        raise ValueError("grouped execution requires a receipt")
    code, ops = compile_program(tensors, layers)
    if split:
        boundaries = set()
        for pc, inst in enumerate(ops):
            if inst[:4] == ("ADD", 0, 0, 9):
                next_pc = pc + 1 + int(ops[pc + 1][0] == "TRACE")
                if ops[next_pc][:3] == ("NORM", 1, 0):
                    boundaries.add(next_pc)
        if contexts != 2 or split not in boundaries:
            raise ValueError("invalid P1 layer boundary")
    program = folder / "program.bin"
    program.write_bytes(code)
    exe = folder / "packed.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            *(["-DP1_TREE"] if tree else []),
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            exe,
        ],
        check=True,
    )
    lines = [str(len(tensors))]
    for t in tensors.values():
        size = {"Q4_K": 144, "Q6_K": 210, "F32": 4}[t.tensor_type.name]
        lines.append(
            f"{t.data_offset} {t.shape[1] if len(t.shape) > 1 else 1} {t.shape[0]} {size}"
        )
    trace = folder / "trace.f32"
    subprocess.run(
        [exe, model, program, trace]
        + ([receipt, str(group), str(contexts), str(split)] if receipt else [])
        + (
            [placement]
            if placement
            else ["fp16"]
            if half
            else ["online"]
            if streaming
            else []
        )
        + (
            ["--rotate", ("check" if audit_rows else "") + str(rotate)]
            if rotate
            else []
        ),
        input=("\n".join(lines + list(map(str, tokens))) + "\n").encode(),
        check=True,
    )
    widths = WIDTHS.copy()
    if layers == 36:
        widths["logits"] = 151936
    values = np.fromfile(trace, dtype="<f4").reshape(len(tokens), sum(widths.values()))
    return dict(
        zip(widths, np.split(values, np.cumsum(list(widths.values()))[:-1], axis=1))
    ), ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1000, 1001, 1002])
    parser.add_argument(
        "--generate", type=int, default=0, help="additional greedy feedback steps"
    )
    parser.add_argument(
        "--receipt", type=Path, help="new directory for P1 functional instruction log"
    )
    parser.add_argument(
        "--group", type=int, default=1, help="prompt positions sharing a packed row"
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="bounded scratch attention, requires --receipt",
    )
    parser.add_argument(
        "--fp16-kv",
        action="store_true",
        help="experimental binary16 KV, online attention",
    )
    parser.add_argument("--placement", choices=("central", "nearby", "pinned"))
    args = parser.parse_args()
    if args.placement and (not args.receipt or args.fp16_kv or args.online):
        parser.error("placement needs a receipt and uses online FP32 KV")
    if args.fp16_kv and not (args.receipt and args.full):
        parser.error("--fp16-kv needs --receipt and --full")
    if not 1 <= args.group <= 128 or (args.group > 1 and not args.receipt):
        parser.error("group must be 1..128 and grouping needs --receipt")
    if (
        args.generate < 0
        or (args.generate and not args.full)
        or len(args.tokens) + args.generate > 128
        or any(t < 0 or t >= 151936 for t in args.tokens)
    ):
        parser.error(
            "invalid token or feedback mode, or exceeded 128-position oracle budget"
        )
    sequence = args.tokens + [-1] * args.generate
    if sha(args.model) != SHA:
        raise ValueError("model hash mismatch")
    tensors = {t.name: t for t in GGUFReader(args.model).tensors}
    layers = 36 if args.full else 1
    if args.receipt:
        args.receipt.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        actual, ops = execute(
            args.model,
            tensors,
            sequence,
            layers,
            Path(tmp),
            args.receipt / "stream.txt" if args.receipt else None,
            group=args.group,
            streaming=args.online,
            half=args.fp16_kv,
            placement=args.placement,
            tree=args.tree,
        )
        digest = sha(Path(tmp) / "trace.f32")
        if args.receipt:
            (args.receipt / "trace.f32").write_bytes(
                (Path(tmp) / "trace.f32").read_bytes()
            )
    emb = tensors["token_embd.weight"]
    if args.generate:
        sequence[len(args.tokens) :] = (
            actual["logits"].argmax(1)[len(args.tokens) - 1 : -1].tolist()
        )
    x = dequantize(emb.data[sequence], emb.tensor_type)
    ref = reference(tensors, x)
    result = dict(
        model=SHA,
        tokens=sequence,
        layers=layers,
        instructions_per_token=len(ops),
        max_abs={},
    )
    if args.tree or args.fp16_kv:
        result.update(
            kv="FP16" if args.fp16_kv else "FP32",
            strict_failures=[],
            failed_positions=[],
        )
    if args.tree:
        result["matvec"] = "tree128"
        result["misses"] = {}
    for key, y in ref.items():
        result["max_abs"][key] = float(np.max(np.abs(actual[key] - y)))
        if args.tree:
            bad = ~np.isclose(actual[key], y, atol=2e-5, rtol=2e-5)
            result["misses"][key] = bad.reshape(len(sequence), -1).sum(axis=1).tolist()
        if args.tree or args.fp16_kv:
            if not np.allclose(actual[key], y, atol=2e-5, rtol=2e-5):
                result["strict_failures"].append(key)
        else:
            np.testing.assert_allclose(
                actual[key], y, atol=2e-5, rtol=2e-5, err_msg=key
            )
    if args.full:
        result["argmax"] = actual["logits"].argmax(1).tolist()
        hidden = ref["output"]
        for layer in range(1, 36):
            hidden = reference(tensors, hidden, layer)["output"]
        hidden = (
            hidden
            / np.sqrt(np.mean(hidden**2, axis=1, keepdims=True) + np.float32(1e-6))
            * tensors["output_norm.weight"].data
        )
        logits = np.concatenate(
            [
                hidden @ dequantize(emb.data[j : j + 256], emb.tensor_type).T
                for j in range(0, len(emb.data), 256)
            ],
            axis=1,
        )
        result["endpoints"] = []
        for a, b in zip(actual["logits"].astype(float), logits.astype(float)):
            diff = a - b
            metrics = dict(
                rmse=float(np.sqrt(np.mean(diff**2))),
                maximum=float(abs(diff).max()),
                cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                reference_top=int(b.argmax()),
            )
            result["endpoints"].append(metrics)
            if not (
                metrics["rmse"] <= 0.15
                and metrics["maximum"] <= 2
                and metrics["cosine"] >= 0.999
                and a.argmax() == b.argmax()
            ):
                if args.tree or args.fp16_kv:
                    result["failed_positions"].append(len(result["endpoints"]) - 1)
                else:
                    raise ValueError(metrics)
    if args.receipt:
        (args.receipt / "execution.json").write_text(
            json.dumps(
                dict(group=args.group, trace_sha256=digest, prompt=len(args.tokens)),
                indent=2,
            )
        )
        (args.receipt / "check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result.get("failed_positions"):
        raise ValueError("logit gate failed")
    if args.tree and result["strict_failures"]:
        raise ValueError("tree intermediate gate failed")


if __name__ == "__main__":
    main()
