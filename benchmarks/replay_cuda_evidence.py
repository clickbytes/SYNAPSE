"""Recheck the retained CUDA timing and board-counter records without GPU access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks import (
    summarize_completion_tradeoff,
    summarize_nvml_no_worker,
    summarize_phase_energy,
    summarize_phase_gemm,
    summarize_phase_penalty,
    summarize_phase_shape,
    summarize_phase_trace_envelope,
    summarize_worker_epochs,
)

ROOT = Path("experiments/phase-control")
EXPECTED_SUMMARIES = (
    "q0027/summary.json",
    "q0028/summary.json",
    "q0029/summary.json",
    "q0030/summary.json",
    "q0031/summary.json",
    "q0032-envelope-summary.json",
    "q0033/summary.json",
    "q0034-completion-summary.json",
)


def extract_capture(archive_path, destination):
    destination.mkdir()
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError(f"{archive_path}: duplicate archive names")
        for name in names:
            if not name or Path(name).name != name or name in (".", "..") or any(c in name for c in "/\\:"):
                raise ValueError(f"{archive_path}: expected a flat capture archive")
            (destination / name).write_bytes(archive.read(name))
    return destination


def replay(root):
    with TemporaryDirectory(prefix="synapse-replay-") as workdir:
        scratch = Path(workdir)
        captures = {}
        for question in (27, 28, 29, 30, 31, 33):
            folder = f"q{question:04d}"
            stem = "nvml" if question in (27, 29) else "timing"
            captures[question] = extract_capture(root / folder / f"raw-{stem}.zip", scratch / folder)
        return (
            summarize_phase_energy.summarize(captures[27]),
            summarize_phase_shape.summarize(captures[28]),
            summarize_nvml_no_worker.summarize(captures[29]),
            summarize_phase_penalty.summarize(captures[28], captures[30]),
            summarize_phase_gemm.summarize(captures[31]),
            summarize_phase_trace_envelope.summarize(root),
            summarize_worker_epochs.summarize(captures[33]),
            summarize_completion_tradeoff.summarize(root),
        )


def main():
    actual_summaries = replay(ROOT)
    for path, summary in zip(EXPECTED_SUMMARIES, actual_summaries, strict=True):
        expected = json.loads((ROOT / path).read_text(encoding="utf-8-sig"))
        actual = json.loads(json.dumps(summary, allow_nan=False))
        if actual != expected:
            raise ValueError(f"{path}: replay differs from archived summary")
        print(f"verified {path}")


if __name__ == "__main__":
    main()
