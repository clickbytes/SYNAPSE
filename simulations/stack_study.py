"""Reproducible, trace-checked component screen of FP32 dot products."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256, shake_256
from itertools import product
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from simulations.accumulation import inner
from simulations.summation_probe import reduce_groups
from simulations.stack_check import verify

LENGTHS = (2560, 9728)
ROWS = (2 * 9728, 2560)
CONTEXTS = (1, 2, 4, 8, 16)
REFUSALS = (
    "issue",
    "dependency",
    "multiplier",
    "adder",
    "store",
    "read_ports",
    "writeback",
)
ROOT = Path("experiments/positions")
SOURCE = Path(__file__).with_name("stack_wave.cpp")


def build(directory):
    exe = directory / "wave.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-pedantic",
            "-Werror",
            str(SOURCE),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


@lru_cache(None)
def fixture(length):
    # Finite operands with fixed signs, exponents and mantissas.
    raw = shake_256(f"synapse/wave/{length}".encode()).digest(17 * length * 4)
    words = np.frombuffer(raw, "<u4")
    bits = (words & np.uint32(0x807FFFFF)) | (((words >> 23) % 16 + 119) << 23)
    return bits.astype("<u4").view("<f4").reshape(17, length)


@lru_cache(None)
def expected(length, balanced):
    data = fixture(length)
    parts = inner(data[:1], data[1:], "balanced_balanced" if balanced else "forward")
    return (
        reduce_groups(parts, "balanced" if balanced else "forward")
        .view("u4")[0]
        .tolist()
    )


def wave(
    exe,
    length,
    balanced,
    contexts,
    words,
    issue,
    mul,
    add,
    keep=False,
    organization="single",
    operands=None,
):
    args = (length, balanced, contexts, words, issue, mul, add)
    path = exe.parent / "source.bin"
    trace = exe.parent / "wave.bin"
    if trace.exists():
        trace.unlink()
    data = fixture(length)[: contexts + 1] if operands is None else operands
    if data.shape != (contexts + 1, length) or data.dtype != np.dtype("<f4"):
        raise ValueError("operand geometry")
    path.write_bytes(data.tobytes())
    row = json.loads(
        subprocess.check_output(
            [exe, *map(lambda x: str(int(x)), args), path, trace, organization]
        )
    )
    peak = row["peak_words"]
    if length in LENGTHS:
        # Worst-case postorder: at most one saved left sum per full
        # power-of-two level, plus one row-level partial for left folds.
        expected_peak = 9 + ((length // 256).bit_length() - 1) if balanced else 3
        if peak != expected_peak:
            raise ArithmeticError("independent stack bound")
    partitions = 2 * ((contexts + 1) // 2) if organization == "parity" else contexts
    if row["legal"] != (peak * partitions <= words):
        raise ArithmeticError("capacity")
    if not row["legal"]:
        if trace.exists():
            raise ArithmeticError("scheduled illegal wave")
        return row
    events = trace.read_bytes()
    check = verify(events, *args, organization=organization)
    if row["cycles"] != check["cycles"] or peak != check["peak_words"]:
        raise ArithmeticError("independent timing")
    if (
        operands is None
        and length % 256 == 0
        and row["bits"] != expected(length, balanced)[:contexts]
    ):
        raise ArithmeticError("FP32 mismatch")
    if row["reads"] != row["writes"] or row["reads"] != contexts * (2 * length - 1):
        raise ArithmeticError("register traffic")
    if row["cycles"] - row["idle"] + row["dual"] != contexts * 2 * length:
        raise ArithmeticError("issue identity")
    if row["word_cycles"] > peak * contexts * row["cycles"]:
        raise ArithmeticError("occupancy")
    row["refusals"] = dict(zip(REFUSALS, row["refusals"], strict=True))
    row["trace_sha256"] = sha256(events).hexdigest()
    if keep:
        row["sample"] = [
            (tick, ctx, chr(op), start, stop, split)
            for tick, ctx, op, start, stop, split in struct.iter_unpack(
                "<IBBHHH", events[: 12 * 64]
            )
        ]
    return row


def tile(exe, length, balanced, c, w, q, a, organization="single"):
    # Rows have no shared partials. Drain before each identical new cohort.
    r = wave(
        exe,
        length,
        balanced,
        c,
        w,
        q,
        2,
        a,
        organization=organization,
        keep=q == 2 and w == 224 and c == 4 and a == 4,
    )
    result = dict(
        length=length,
        balanced=balanced,
        contexts=c,
        words=w,
        issue=q,
        adder=a,
        legal=r["legal"],
        peak_words=r["peak_words"],
    )
    if r["legal"]:
        waves = 16 // c
        cycles = waves * r["cycles"]
        result.update(
            cycles=cycles,
            wave=r,
            waves=waves,
            operand_bytes=16 * length * 8,
            stack_bytes=4 * waves * (r["reads"] + r["writes"]),
            output_bytes=16 * 4,
            useful_products=16 * length,
            adds=16 * (length - 1),
            idle=waves * r["idle"],
            dual=waves * r["dual"],
        )
    return result


def summarize(rows):
    points = []
    for w, q, a in product((48, 224), (1, 2), (1, 4)):
        budget = [
            r
            for r in rows
            if r["words"] == w and r["issue"] == q and r["adder"] == a and r["legal"]
        ]
        totals = {}
        for flag, order in ((False, "forward"), (True, "balanced")):
            best = []
            for length, nrows in zip(LENGTHS, ROWS, strict=True):
                x = min(
                    (
                        r
                        for r in budget
                        if r["length"] == length and r["balanced"] == flag
                    ),
                    key=lambda r: (r["cycles"], r["contexts"]),
                )
                best.append(
                    dict(
                        length=length,
                        contexts=x["contexts"],
                        cycles=x["cycles"],
                        tiles=nrows // 16,
                    )
                )
            totals[order] = dict(
                best=best, cycles=sum(x["cycles"] * x["tiles"] for x in best)
            )
        points.append(
            dict(
                words=w,
                issue=q,
                adder=a,
                **totals,
                delta=totals["balanced"]["cycles"] - totals["forward"]["cycles"],
            )
        )
    return points


def run(organization="single"):
    with TemporaryDirectory() as tmp:
        exe = build(Path(tmp))
        for length, flag in product(LENGTHS, (False, True)):
            sanity = wave(exe, length, flag, 1, 224, 1, 1, 1)
            if sanity["cycles"] != 2 * length:
                raise ArithmeticError("unit latency control")
        rows = [
            tile(exe, length, b, c, w, q, a, organization)
            for length, b, c, w, q, a in product(
                LENGTHS, (False, True), CONTEXTS, (48, 224), (1, 2), (1, 4)
            )
        ]
    points = summarize(rows)
    return dict(
        multiplier=2,
        fixture_sha256={
            str(length): sha256(fixture(length).tobytes()).hexdigest()
            for length in LENGTHS
        },
        admitted=sum(r["legal"] for r in rows),
        rows=rows,
        points=points,
        outcomes=dict(
            Counter(
                "tie"
                if p["delta"] == 0
                else "forward"
                if p["delta"] > 0
                else "balanced"
                for p in points
            )
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = json.dumps(run(), indent=2)
    if args.check:
        if json.loads(d) != json.loads((ROOT / "pipeline.json").read_text()):
            raise ValueError("pipeline receipt drift")
        print("Verified native traces, outputs, timing and selection")
    else:
        print(d)
