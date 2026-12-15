"""Reproduce the Q-0036 matched-runner compute operator contrast."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path, PureWindowsPath
from statistics import median

from benchmarks.summarize_phase_gemm import score_capture
from benchmarks.verify_captured_run import _decode_json

CELLS = tuple(product(("recurrence", "gemm"), ("own", "other")))
DIRECTIONS = ("cm", "mc")
ENV = {
    "CUDA_MODULE_LOADING": "EAGER",
    "CUDA_DEVICE_MAX_CONNECTIONS": "8",
    "CUDA_DEVICE_MAX_COPY_CONNECTIONS": None,
    "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": None,
    "CUBLAS_WORKSPACE_CONFIG": None,
}


def summarize(directory, run):
    digest = run["executable_sha256"]
    processes = {}
    identity = stream_checksum = None
    for block in range(4):
        order = CELLS if block < 2 else CELLS[2:] + CELLS[:2]
        if block % 2:
            order = order[::-1]
        for position, (kernel, route) in enumerate(order):
            stem = f"q36-{block}-{kernel}-{route}"
            receipt = _decode_json((directory / f"{stem}.json").read_bytes(), stem)
            expected = dict(block=block, position=position, kernel=kernel, route=route, returncode=0,
                            executable_sha256=digest, env=ENV)
            if any(type(receipt.get(k)) is not type(v) or receipt.get(k) != v for k, v in expected.items()):
                raise ValueError(f"{stem}: invalid process receipt")
            args = ["--n", "1024", "--prime-route", route, "--block", str(block), "--compute-kernel", kernel]
            argv = receipt.get("argv")
            if (not isinstance(argv, list) or len(argv) != len(args) + 1 or receipt.get("argc") != len(argv)
                    or PureWindowsPath(argv[0]).name != "q36-phase-gemm-probe.exe" or argv[1:] != args):
                raise ValueError(f"{stem}: executable arguments differ")
            raw = (directory / f"{stem}.out").read_bytes()
            identity, stream_checksum, ratios, classification, solo = score_capture(
                raw, stem, 1024, block, route, identity, stream_checksum, kernel)
            processes[kernel, route, block] = dict(kernel=kernel, route=route, block=block, position=position,
                                                  ratios=ratios, classification=classification, solo_ms=solo,
                                                  stdout_sha256=hashlib.sha256(raw).hexdigest())
    counts = {}
    for kernel, route in CELLS:
        rows = [processes[kernel, route, block] for block in range(4)]
        counts[f"{kernel}-{route}"] = {
            "classes": {label: sum(r["classification"] == label for r in rows)
                        for label in ("faster", "slower", "mixed")},
            "median_ratios": {d: median(r["ratios"][d] for r in rows) for d in DIRECTIONS},
            "median_solo_ms": {op: median(r["solo_ms"][op] for r in rows) for op in ("gemm", "stream")},
        }
    positive = (counts["recurrence-own"]["classes"]["faster"] >= 3
                and counts["recurrence-other"]["classes"]["slower"] >= 3)
    negative = all(counts[f"gemm-{route}"]["classes"]["mixed"] >= 3 for route in ("own", "other"))
    contrasts = {
        kernel: {d: median(processes[kernel, "other", block]["ratios"][d] -
                           processes[kernel, "own", block]["ratios"][d] for block in range(4))
                 for d in DIRECTIONS} for kernel in ("recurrence", "gemm")
    }
    return dict(schema="synapse-matched-operator/0.1", status="complete", identity=identity,
                stream_checksum=stream_checksum, cells=counts, median_paired_route_contrast=contrasts,
                recurrence_positive_control=positive, gemm_transfer_absent=negative,
                operator_contrast_passes=positive and negative, processes=list(processes.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run = json.loads(Path("experiments/phase-control/matched-operator-run.json").read_bytes())
    result = summarize(args.directory, run)
    print(json.dumps(result, indent=2, allow_nan=False))
