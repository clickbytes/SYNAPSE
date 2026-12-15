"""P1 FP32 KV working set and request-local prefix spill accounting."""

import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "experiments/phase2"
LENGTHS = (1, 4, 5, 128, 512, 1152, 4096, 8192, 32768, 40960)
LIMIT = 4 * 1024**2
KV = 2 * 8 * 128 * 4
STEP = 36 * KV
SCRATCH = 4 * KV + 32 * (128 + 2) * 8


def fixed():
    grid = json.loads((ROOT / "composition.json").read_text())["rows"]
    allocation = json.loads((ROOT / "reuse/timing.json").read_text())[-1]["allocation"]
    if any(grid[i]["allocated"] != sum(allocation.values()) for i in [137, 167]):
        raise ValueError("control drift")
    return sum(v for k, v in allocation.items() if k not in ("kv", "history", "scores"))


def account(n, base, limit=LIMIT):
    if type(n) is not int or not 1 <= n <= 40960:
        raise ValueError("context length")
    capacity = (limit - base - SCRATCH) // STEP
    if capacity < 0:
        raise ValueError("insufficient SRAM")
    spilled = max(0, n - capacity)
    return dict(
        length=n,
        legacy_full_bytes=base + n * (STEP + KV + 8),
        legacy_external_staging_bytes=base + n * (KV + 8),
        local_bytes=base + SCRATCH + min(n, capacity) * STEP,
        overflow_bytes=spilled * STEP,
        external_last_read=spilled * STEP,
        external_last_write=STEP if spilled else 0,
        all_external_last=(n + 1) * STEP,
        external_cumulative=STEP * (spilled + spilled * (spilled + 1) // 2),
    )


def numerical(lengths):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "attention.exe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                Path(__file__).with_name("attention_check.cpp"),
                "-o",
                exe,
            ],
            check=True,
        )
        result = subprocess.check_output(
            [exe], input=" ".join(map(str, lengths)), text=True
        )
    records = []
    for n, line in zip(lengths, result.splitlines(), strict=True):
        length, error, different = line.split()
        if int(length) != n:
            raise ValueError("wrong length")
        records.append(dict(length=n, max_abs=float(error), unequal=int(different)))
    return records


def run():
    base = fixed()
    return dict(
        fixed=base,
        scratch=SCRATCH,
        capacity=(LIMIT - base - SCRATCH) // STEP,
        ledger=[account(n, base) for n in LENGTHS],
        checks=numerical(LENGTHS),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
