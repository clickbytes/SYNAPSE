"""Audit every rotated projection against the unrotated FP32 tree."""

import json
from pathlib import Path
import tempfile
from simulations.packed import SHA, sha, GGUFReader, execute

ROOT = Path("experiments/phase2")


def run(model=Path("dist/q.gguf")):
    if sha(model) != SHA:
        raise ValueError("model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    baseline = json.loads((ROOT / "tree-execution.json").read_text())
    traffic = json.loads((ROOT / "activation.json").read_text())["rows"]
    for r in (4, 8):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stream = folder / "stream.txt"
            execute(
                model,
                tensors,
                [1000, 1001, 1002, 88],
                36,
                folder,
                stream,
                tree=True,
                rotate=r,
                audit_rows=True,
            )
            count, rows, payload, misses, audit, *tokens = map(
                int, (folder / "trace.f32.rows").read_text().split()
            )
            expected = next(
                x["activation_bytes"] for x in traffic if x["reuse"] and x["r"] == r
            )
            digest = sha(folder / "trace.f32")
            same = stream.read_text() == (ROOT / "p1/stream.txt").read_text()
            passed = bool(
                same
                and digest == baseline["trace_sha256"]
                and audit
                and count == 1012
                and rows == 4 * 78616 * 16
                and misses == 0
                and payload == 4 * expected
                and tokens == [expected] * 4
            )
            yield dict(
                rotation=r,
                projections=count,
                rows=rows,
                mismatches=misses,
                activation_bytes=payload,
                bytes_per_token=tokens,
                trace_sha256=digest,
                same_stream=same,
                passed=passed,
            )


if __name__ == "__main__":
    results = []
    for row in run():
        print(json.dumps(row), flush=True)
        results.append(row)
    if not all(x["passed"] for x in results):
        raise ValueError("rotation failed")
