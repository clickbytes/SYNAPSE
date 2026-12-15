"""Reproduce the registered I-0002 endpoint comparison from raw captures."""

from pathlib import Path
import tempfile
from zipfile import ZipFile

from analysis.quality import audit
from benchmarks.paired import dump, require
from simulations.reference import BASE


def main():
    with tempfile.TemporaryDirectory() as work:
        for name in ("initial", "paired"):
            with ZipFile(BASE / (name + ".zip")) as archive:
                archive.extractall(work)
        captures = audit(Path(work) / "pairs")["pairs"]
    rows = []
    for pair in sorted(captures, key=lambda x: x["context"]):
        for index, phase in enumerate(("prefill", "decode")):
            rows.append(
                dict(
                    context=pair["context"],
                    phase=phase,
                    accepted=pair["accepted"],
                    rmse=pair["errors"][index]["rmse"],
                    top={
                        b: v["top_two_low_to_high"][index][-1]
                        for b, v in pair["backends"].items()
                    },
                    margin={
                        b: v["margins"][index] for b, v in pair["backends"].items()
                    },
                )
            )
    require(
        len(rows) == 22 and sum(r["accepted"] for r in rows) == 20,
        "incomplete registered coverage",
    )
    excess = {}
    maxima = {}
    for phase in ("prefill", "decode"):
        control = max(
            (r for r in rows if r["phase"] == phase and r["accepted"]),
            key=lambda r: r["rmse"],
        )
        maxima[phase] = control
        excess[phase] = (
            next(
                r["rmse"] for r in rows if r["phase"] == phase and r["context"] == 1152
            )
            - control["rmse"]
        )
    dump(
        BASE / "endpoint-audit.json",
        dict(
            rows=rows,
            short_maxima=maxima,
            first_repeat_zero_based=997,
            excess=excess,
            signature=excess["prefill"] > 0 and excess["prefill"] > excess["decode"],
        ),
    )


if __name__ == "__main__":
    main()
