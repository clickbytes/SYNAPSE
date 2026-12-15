"""Verify I-0002 offline and emit proposed Q-0040 controls (no collection).

python -m analysis.periodicity [new-manifest.json]
The optional output must be a new file. SHA256 covers compact JSON token arrays.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from analysis.manifest import digest
from analysis.quality import audit
from benchmarks.paired import require
from simulations.reference import BASE


def first_repeat(ids):
    seen = set()
    for i, token in enumerate(ids):
        if token in seen:
            return i
        seen.add(token)
    return None


def controls(ids):
    require(len(ids) == 1152 + 32, "trace length")
    prompt, continuation = ids[:1152], ids[1152:]
    boundary = first_repeat(prompt)
    require(boundary is not None, "missing repetition")
    count = len(prompt) - boundary
    require(prompt[boundary:] == prompt[:count], "unexpected suffix")
    cases = []
    for offset in (0, 10000, 20000):
        prefix = [t + offset for t in prompt[:boundary]]
        tail = prefix[:count]
        for treatment, suffix in {
            "periodic": tail,
            "reverse": tail[::-1],
            "reverse_keep_last": tail[:-1][::-1] + tail[-1:],
            "unique": list(range(max(prefix) + 1, max(prefix) + count + 1)),
        }.items():
            tokens = prefix + suffix + continuation
            require(min(tokens) >= 0 and max(tokens) < 151936, "vocabulary")
            encoded = json.dumps(tokens, separators=(",", ":")).encode()
            cases.append(dict(prefix_offset=offset, treatment=treatment,
                              ids=tokens, sha256=sha256(encoded).hexdigest()))
    return dict(status="proposal only", chunks=[512, 256], context=1152,
                first_repeat_zero_based=boundary, cases=cases)


def compare(actual, expected, path="root"):
    """Strict types, coverage, order and values, allowing reduction roundoff."""
    require(type(actual) is type(expected), path)
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), path)
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), path)
        for i, item in enumerate(expected):
            compare(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float):
        require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-12), path)
    else:
        require(actual == expected, path)


def verify():
    hashes = json.loads((BASE / "hashes.json").read_text())
    with TemporaryDirectory() as work:
        for name in ("initial.zip", "paired.zip"):
            require(digest(BASE / name) == hashes[name], name)
            with ZipFile(BASE / name) as archive:
                archive.extractall(work)
        root = Path(work) / "pairs"
        pairs = audit(root)["pairs"]  # includes submitted trace and receipt checks
        traces = []
        for backend in ("cpu", "gpu"):
            lines = (root / "1152" / (backend + ".log")).read_text(errors="replace")
            for line in lines.splitlines():
                if line.startswith("submitted "):
                    traces.append(list(map(int, line.split()[2:])))
        require(len(traces) == 22 and all(t == traces[0] for t in traces), "traces")
    manifest = controls(traces[0])
    rows = []
    phases = ("prefill", "decode")
    for pair in sorted(pairs, key=lambda p: p["context"]):
        for i, phase in enumerate(phases):
            backends = pair["backends"]
            rows.append(dict(context=pair["context"], phase=phase,
                             accepted=pair["accepted"], rmse=pair["errors"][i]["rmse"],
                             top={b: v["top_two_low_to_high"][i][1] for b, v in backends.items()},
                             margin={b: v["margins"][i] for b, v in backends.items()}))
    require(len(rows) == 22 and all(r["accepted"] == (r["context"] < 1152)
                                    for r in rows), "historical coverage")
    maxima, excess = {}, {}
    for phase in phases:
        group = [r for r in rows if r["phase"] == phase]
        maxima[phase] = max(group[:-1], key=lambda r: r["rmse"])
        excess[phase] = group[-1]["rmse"] - maxima[phase]["rmse"]
    expected = dict(rows=rows, short_maxima=maxima, excess=excess,
                    first_repeat_zero_based=manifest["first_repeat_zero_based"],
                    signature=excess["prefill"] > max(0, excess["decode"]))
    compare(json.loads((BASE / "endpoint-audit.json").read_text()), expected)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    proposal = verify()
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            json.dump(proposal, file, allow_nan=False)
    print("Verified 22 endpoints. First repeated prompt position (zero-based):",
          proposal["first_repeat_zero_based"])
