"""Independent offline ledger, including the negative 1152 case."""

from pathlib import Path, PureWindowsPath
import json
import re
import sys
import numpy as np
from benchmarks.paired import SHORT, check_pair, dump, eligible, require, sha
from simulations.reference import BASE


def audit(root):
    versions = {
        k: json.loads((root / (k + ".json")).read_text())
        for k in ("identity", "continuation", "corrected")
    }
    require(
        versions["identity"]["files"] == versions["continuation"]["files"],
        "collector changed",
    )
    out = []
    for n in SHORT["train"] + [1152] + SHORT["validation"] + SHORT["test"]:
        reps = 10 if n in SHORT["train"] + [1152] else 5
        version = (
            "identity" if reps == 10 else "continuation" if n == 256 else "corrected"
        )
        d = root / str(n)
        errors = check_pair(d, n, reps)
        pair = {
            "context": n,
            "identity": version,
            "reps": reps,
            "accepted": eligible(errors),
            "errors": errors,
            "backends": {},
        }
        for b in ("cpu", "gpu"):
            rec = json.loads((d / (b + ".receipt")).read_text())
            cmd = rec["cmd"]
            require(
                rec["returncode"] == 0
                and len(cmd) == 6
                and cmd[2:5] == [b, str(n), str(reps)]
                and [PureWindowsPath(cmd[i]).name for i in (0, 1, 5)]
                == ["matched.exe", "q.gguf", b + ".f32"],
                "invocation",
            )
            for ext in (".log", ".jsonl", ".f32"):
                require(sha(d / (b + ext)) == rec["hashes"][b + ext], "digest")
            log = (d / (b + ".log")).read_text(errors="replace")
            backend = "CUDA0" if b == "gpu" else "CPU"
            require(
                re.search(backend + r"\s+KV buffer size\s*=\s*288\.00 MiB", log), "KV"
            )
            require(
                "Q4_K - Medium" in log and "bytes=2491323904" in log, "quantization"
            )
            if b == "cpu":
                require("CPU_Mapped model buffer size" in log, "CPU weights")
            logits = np.fromfile(d / (b + ".f32"), dtype="<f4").reshape((2, -1))
            idx = np.argsort(logits, axis=1)[:, -2:]
            vals = np.take_along_axis(logits, idx, axis=1)
            pair["backends"][b] = dict(
                build=versions[version]["files"]["matched.exe"],
                hashes=rec["hashes"],
                seconds=rec["seconds"],
                init_ms=float(re.search(r"init_including_load_ms=([0-9.]+)", log)[1]),
                top_two_low_to_high=idx.tolist(),
                margins=(vals[:, 1] - vals[:, 0]).tolist(),
                placement=backend,
                kv_mib=288,
            )
        out.append(pair)
    return dict(builds=versions, pairs=out)


if __name__ == "__main__":
    dump(BASE / "quality.json", audit(Path(sys.argv[1])))
