"""Audit one four-context P1 stream against its independent greedy executions."""

from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import tempfile
import numpy as np
from simulations.p1_reuse import ARCHIVE, read

START = (147, 6543, 104, 31)
STEPS = 3
PCS = 697
ROOT = Path("experiments/sharing")


def digest(x):
    return sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()


def stream(rows):
    return sha256(
        "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()
    ).hexdigest()


def expected(template, ids):
    count = len(ids)
    if len(template) != STEPS * PCS or any(len(a) != STEPS for a in ids):
        raise ValueError("coverage")
    for j, row in enumerate(template):
        pos, token, pc, op, *_ = row
        if divmod(j, PCS) != (pos, pc):
            raise ValueError("instruction order")
        for lane, tokens in enumerate(ids):
            r = row.copy()
            r[0] = pos * count + lane
            r[1] = tokens[pos]
            if lane and op == 2:
                r[8] = 0
            yield r


def execute_case(model, tensors, path, starts):
    from simulations.packed import execute, WIDTHS

    n = len(starts)
    path.mkdir()
    trace, ops = execute(
        model,
        tensors,
        list(starts) + [-1] * ((STEPS - 1) * n),
        36,
        path,
        path / "stream.txt",
        group=n,
        contexts=n,
    )
    if len(ops) != PCS or set(trace) != set(WIDTHS) | {"logits"}:
        raise ValueError("program")
    for k, width in dict(WIDTHS, logits=151936).items():
        if trace[k].shape != (STEPS * n, width) or not np.isfinite(trace[k]).all():
            raise ValueError(k)
    winners = np.argmax(trace["logits"], axis=1).reshape(STEPS, n).T.tolist()
    inputs = [[s, *scores[:-1]] for s, scores in zip(starts, winners, strict=True)]
    log = read(path / "stream.txt")
    if log != list(expected(read(ARCHIVE / "stream.txt")[: PCS * STEPS], inputs)):
        raise ValueError("instruction or feedback mismatch")
    receipt = dict(
        inputs=inputs,
        winners=winners,
        words=sum(t.size for t in trace.values()),
        program=sha256((path / "program.bin").read_bytes()).hexdigest(),
        stream=stream(log),
        instructions=len(log),
        positions=[
            dict(
                model=sum(r[8] for r in log if r[0] // n == step),
                kv=sum(r[10] for r in log if r[0] // n == step),
            )
            for step in range(STEPS)
        ],
    )
    print("verified", list(starts), file=sys.stderr, flush=True)
    return trace, receipt


def compare(iso, shared, lane):
    out = {}
    for name, x in iso.items():
        y = shared[name][lane :: len(START)]
        if x.shape != y.shape:
            raise ValueError("trace alignment")
        out[name] = dict(
            isolated=digest(x),
            shared=digest(y),
            unequal=np.count_nonzero(x.view("<u4") != y.view("<u4"), axis=1).tolist(),
        )
    return out


def run(model):
    from gguf import GGUFReader
    from simulations.packed import sha, SHA

    if sha(model) != SHA:
        raise ValueError("model digest")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        shared, group = execute_case(model, tensors, folder / "group", START)
        lanes = []
        for i, s in enumerate(START):
            iso, row = execute_case(model, tensors, folder / str(i), (s,))
            lanes.append(dict(**row, probes=compare(iso, shared, i)))
    payload = sum(p["model"] for lane in lanes for p in lane["positions"])
    new = sum(p["model"] for p in group["positions"])
    errors = sum(
        sum(probe["unequal"]) for lane in lanes for probe in lane["probes"].values()
    )
    routes = all(
        row["program"] == group["program"]
        and all(row[k][0] == group[k][i] for k in ("winners", "inputs"))
        for i, row in enumerate(lanes)
    )
    return dict(
        model=SHA,
        lanes=lanes,
        group=group,
        serial_bytes=payload,
        shared_bytes=new,
        unequal_words=errors,
        routes_match=routes,
        passed=routes and errors == 0 and 10 * new <= 3 * payload,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(p.parse_args().model), indent=2, allow_nan=False))
