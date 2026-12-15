"""Audit shipping evidence without executing CUDA. Run as python -m analysis.replay."""

from analysis.manifest import digest as portable_hash
from analysis.quality import audit
from simulations.control import audit as audit_controls
import json
import math
from analysis.comparison import build
from benchmarks.paired import check_pair, eligible
from benchmarks.summarize_cpu_memory_pilot import summarize_cpu_memory_pilot
from pathlib import Path
import tempfile
from zipfile import ZipFile

from benchmarks.paired import require
from benchmarks.review_cpu_memory_pilot import review_cpu_memory_pilot
from simulations.reference import BASE, evaluate
from analysis.metrics import primitives


def main():
    for name, digest in json.loads((BASE / "hashes.json").read_text()).items():
        require(portable_hash(BASE / name) == digest, name)
    with tempfile.TemporaryDirectory() as work:
        for name in ("pilot", "idle", "initial", "paired", "controls"):
            with ZipFile(BASE / (name + ".zip")) as z:
                z.extractall(work)
        for folder in ("pilot5", "idle"):
            d = Path(work) / folder
            r = review_cpu_memory_pilot(
                "experiments/configurations/pilot.json",
                [x.parent for x in d.glob("*/stdout.txt")],
                d / "journal.json",
            )
            require(r["paired_comparison_eligible"], folder)
            captured = summarize_cpu_memory_pilot(r)
            saved = json.loads(
                (BASE / ("idle.json" if folder == "idle" else "pilot.json")).read_text()
            )
            require(captured["comparisons"] == saved["comparisons"], "pilot summary")
        followup=audit_controls(Path(work)/"controls")
        saved_control=json.loads((BASE/"control.json").read_text())
        require(followup["missing"]==[704] and followup["passed"] is None,"S3 coverage")
        require(followup["rows"]==saved_control["rows"],"control predictions")
        pairs = Path(work) / "pairs"
        errors = check_pair(pairs / "1152", 1152, 10)
        require(not eligible(errors), "negative control")
        for a, b in zip(errors, json.loads((BASE / "failure1152.json").read_text())):
            require(
                all(math.isclose(a[k], b[k], rel_tol=1e-12) for k in a),
                "negative drift",
            )
        require(
            json.loads((pairs / "fit.json").read_text())
            == json.loads((BASE / "fit.json").read_text()),
            "frozen fit",
        )
        verified = audit(pairs)
        saved = json.loads((BASE / "quality.json").read_text())
        for new, old in zip(verified["pairs"], saved["pairs"]):
            for x, y in zip(new["errors"], old["errors"]):
                require(
                    all(math.isclose(x[k], y[k], rel_tol=1e-12) for k in x),
                    "error drift",
                )
            new["errors"] = old["errors"]
        require(verified == saved, "quality ledger")
        reference = evaluate(pairs, "test")
        require(
            build() == (BASE / "comparison.md").read_text(encoding="utf8"),
            "comparison drift",
        )
        summary = json.loads((BASE / "summary.json").read_text())
        for k, v in reference.items():
            require(v == summary[k], k)
        cpu, gpu = primitives()
        require(cpu == summary["cpu"] and gpu == summary["gpu"], "primitive drift")
    print(
        "Both CPU journals, primitive grids, raw paired receipts and frozen fit reproduced."
    )


if __name__ == "__main__":
    main()
