"""Check P1 binary16 storage against NumPy and report attention deltas."""

from pathlib import Path
import tempfile
import subprocess
import json
import numpy as np
from simulations.residency import LENGTHS, STEP, SCRATCH, LIMIT, fixed


def verify(exe, tmp):
    values = np.arange(65536, dtype="<u2").view("<f2")
    finite = values[np.isfinite(values)].astype("<f4")
    positive = finite[: len(finite) // 2]
    mid = (positive[:-1] + positive[1:]) / 2
    ties = np.concatenate([mid, -mid])
    sample = np.random.default_rng(17).normal(size=(2, 1024)).astype("<f4").ravel()
    cases = np.concatenate(
        [
            finite,
            ties,
            np.nextafter(ties, np.float32(np.inf)),
            np.nextafter(ties, np.float32(-np.inf)),
            sample,
            [65520, -65520, np.inf, -np.inf, np.nan],
        ]
    ).astype("<f4")
    with np.errstate(over="ignore"):
        ref = cases.astype("<f2")
    words = ref.view("<u2").copy()
    words[~np.isfinite(ref)] = 65535
    source = tmp / "cases"
    result = tmp / "words"
    cases.tofile(source)
    subprocess.run([exe, source, result], check=True)
    np.testing.assert_array_equal(np.fromfile(result, dtype="<u2"), words)
    return len(cases)


def run():
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        exe = tmp / "half.exe"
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
        count = verify(exe, tmp)
        log = subprocess.check_output(
            [exe, "half"], input=" ".join(map(str, LENGTHS)), text=True
        )
    rows = []
    for n, line in zip(LENGTHS, log.splitlines(), strict=True):
        length, error, different = line.split()
        if int(length) != n or not np.isfinite(float(error)):
            raise ValueError(n)
        rows.append(dict(length=n, max_abs=float(error), unequal=int(different)))
    return dict(
        conversions=count,
        scratch=SCRATCH,
        position_bytes=STEP // 2,
        capacity=(LIMIT - fixed() - SCRATCH) // (STEP // 2),
        checks=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
