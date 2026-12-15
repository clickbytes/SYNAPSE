"""ISA 1 host tools and independent engineering fixture."""

import json, subprocess, tempfile, sys
from pathlib import Path
import numpy as np
from simulations.events import simulate

OPS = "HALT LOAD STORE ADD MUL MATMUL SCORE RMSNORM SOFTMAX SILU ROPE KV_WRITE KV_READ DEQUANT".split()
WORK = [0, 0, 0, 16, 16, 128, 144, 72, 60, 48, 80, 16, 16, 32]


def assemble(source):
    data = bytearray([1])
    for line in source.splitlines():
        name, *args = line.split()
        i = OPS.index(name)
        if len(args) != (0 if not i else 3 if 3 <= i <= 6 else 2) or data[-4:] == bytes(
            4
        ):
            raise ValueError(line)
        data.extend([i, *map(int, args), *([0] * (3 - len(args)))])
    if data[-4:] != bytes(4):
        raise ValueError("missing HALT")
    return bytes(data)


def disassemble(data):
    if data[:1] != b"\1" or len(data) % 4 != 1:
        raise ValueError("bad ISA")
    lines = []
    for p in range(1, len(data), 4):
        i, d, a, b = data[p : p + 4]
        if i >= len(OPS):
            raise ValueError(i)
        lines.append(
            " ".join(
                map(
                    str,
                    [OPS[i]] + ([] if not i else [d, a, b] if 3 <= i <= 6 else [d, a]),
                )
            )
        )
    source = "\n".join(lines)
    if assemble(source) != data:
        raise ValueError("noncanonical encoding")
    return source


def execute(exe, source, memory):
    code = assemble(source)
    disassemble(code)
    header = (
        str(len(memory))
        + "\n"
        + "".join(" ".join(map(str, x.flatten().tolist())) + "\n" for x in memory)
    )
    output = subprocess.run(
        [exe], input=header.encode() + code, stdout=subprocess.PIPE, check=True
    )
    lines = output.stdout.splitlines()
    rows = []
    for pc, line in enumerate(source.splitlines()):
        i, d, a, b = code[1 + 4 * pc : 5 + 4 * pc]
        values = list(map(float, lines[pc].split())) if i else []
        rows.append(
            dict(
                pc=pc,
                op=OPS[i],
                dst=d if i > 0 and i != 2 else -1,
                src=[] if i < 2 else [a, b] if 3 <= i <= 6 else [a],
                bytes=64 if i in (1, 2) else 0,
                size=64 if i and i != 2 else 0,
                work=WORK[i],
                values=values,
                assembly=line,
            )
        )
    return rows


PROGRAM = """LOAD 0 0
LOAD 1 1
DEQUANT 2 1
LOAD 3 2
LOAD 4 3
LOAD 5 4
LOAD 6 5
LOAD 7 6
LOAD 8 7
LOAD 9 8
RMSNORM 10 0
MATMUL 11 10 2
MATMUL 12 10 3
MATMUL 13 10 4
ROPE 14 11
ROPE 15 12
KV_WRITE 16 15
KV_WRITE 17 13
KV_READ 18 16
KV_READ 19 17
SCORE 20 14 18
SOFTMAX 21 20
MATMUL 22 21 19
MATMUL 23 22 5
ADD 24 0 23
RMSNORM 25 24
MATMUL 26 25 6
SILU 27 26
MATMUL 28 25 7
MUL 29 27 28
MATMUL 30 29 8
ADD 31 30 24
RMSNORM 32 31
MATMUL 33 32 9
STORE 9 33
HALT"""


def inputs(seed=17):
    rng = np.random.default_rng(seed)
    mem = rng.normal(0, 0.35, (9, 4, 4)).astype("f").astype(float)
    mem[1] = rng.integers(16, size=(4, 4))
    return mem


def fixture(exe, seed=17):
    mem = inputs(seed)
    rows = execute(exe, PROGRAM, mem)
    x, w, k, v, o, g, u, d, h = mem

    def norm(a):
        return a / np.sqrt((a * a).mean(1, keepdims=True) + 1e-5)

    def rotate(a):
        z = a[:, ::2] + 1j * a[:, 1::2]
        return np.ascontiguousarray(
            z * np.exp(1j * np.outer(np.arange(4), [1, 0.01]))
        ).view(float)

    q = (w - 8) / 8
    n = norm(x)
    a, b, c = n @ q, n @ k, n @ v
    r, s = rotate(a), rotate(b)
    scores = r @ s.T / 2
    probs = np.tril(np.exp(scores))
    probs /= probs.sum(1, keepdims=True)
    att = probs @ c
    y = x + att @ o
    f = norm(y)
    gate = f @ g
    silu = gate / (1 + np.exp(-gate))
    product = silu * (f @ u)
    z = y + product @ d
    logits = norm(z) @ h
    golden = [
        x,
        w,
        q,
        *mem[2:],
        n,
        a,
        b,
        c,
        r,
        s,
        s,
        c,
        s,
        c,
        scores,
        probs,
        att,
        att @ o,
        y,
        f,
        gate,
        silu,
        f @ u,
        product,
        product @ d,
        z,
        norm(z),
        logits,
        logits,
    ]
    errors = []
    for row, target in zip(rows[:-1], golden, strict=True):
        actual = np.array(row["values"]).reshape(4, 4)
        np.testing.assert_allclose(actual, target, atol=2e-5, rtol=2e-5)
        errors.append(float(abs(actual - target).max()))
    return rows, max(errors)


def physical(t):
    # Illustrative brackets, pJ per operation or byte; seconds at assumed 1 GHz.
    dynamic = sum(
        t[k] * v for k, v in dict(work=1, sram_bytes=5, external_bytes=100).items()
    )
    return dict(
        dynamic_pJ=[dynamic / 2, dynamic * 2],
        component_W=[
            dynamic / 2 / t["cycles"] / 1000 + 0.01,
            dynamic * 2 / t["cycles"] / 1000 + 0.1,
        ],
        area_mm2="unavailable",
        thermal="unavailable",
        status="SPECULATIVE",
    )


def compile_core(folder):
    exe = Path(folder).resolve() / "core.exe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-ffp-contract=off",
            str(Path(__file__).with_name("core.cpp")),
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


if __name__ == "__main__":
    from simulations.discovery import run
    from simulations.view import render

    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        rows, error = fixture(compile_core(temp))
    timing = simulate(rows)
    report = dict(
        rows=rows,
        error=error,
        timing=timing,
        physical=physical(timing),
        discovery=run(rows),
    )
    (folder / "memory.json").write_text(json.dumps(inputs().tolist()))
    (folder / "layer.asm").write_text(PROGRAM)
    (folder / "layer.bin").write_bytes(assemble(PROGRAM))
    (folder / "trace.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (folder / "index.html").write_text(
        render(report, linked=(folder / "p1.html").exists()), encoding="utf8"
    )
    print(error, {k: v for k, v in timing.items() if k != "events"})
