"""Run frozen mixed-position and suspended plans on unchanged P1 kernels."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
from simulations.sharing_private import ROOT, START, PCS, STEPS, digest, stream
from simulations.p1_reuse import ARCHIVE, read


def plan(name):
    if name == "mixed":
        rows = json.loads((ROOT / "service.json").read_text())["cases"]
        (r,) = [
            r
            for r in rows
            if r["bus"] == 8
            and r["organization"] == "packed"
            and r["policy"] == "guard"
            and r["pattern"] == "together"
            and r["scale"] == 2
        ]
        return [(0, PCS, p["lanes"]) for p in r["passes"]], r["totals"]["model"]
    if name != "suspended":
        raise ValueError("unregistered plan")
    d = json.loads((ROOT / "interrupt.json").read_text())

    def match(r):
        return r["organization"] == "packed" and r["delay"] == [1, 4] and r["bus"] == 32

    (example,) = [r for r in d["examples"] if match(r)]
    (case,) = [
        r for r in d["cases"] if match(r) and r["period"] == 4 and r["switch"] == 4096
    ]
    return [
        (*event["pc"], event["lanes"])
        for event in example["events"]
        if event["kind"] == "execution"
    ], case["model"]


def instructions(segments, inputs):
    rows = read(ARCHIVE / "stream.txt")
    done = [0] * 4
    for start, end, group in segments:
        if not (0 <= start < end <= PCS and group and len(set(group)) == len(group)):
            raise ValueError("fragment")
        for pc in range(start, end):
            for j, i in enumerate(group):
                if not 0 <= i < 4:
                    raise ValueError("lane")
                age, cursor = divmod(done[i], PCS)
                if cursor != pc or age >= STEPS:
                    raise ValueError("cursor")
                r = rows[done[i]].copy()
                r[0] = 4 * age + i
                r[1] = inputs[i][age]
                if j and r[3] == 2:
                    r[8] = 0
                done[i] += 1
                yield r
    if done != [STEPS * PCS] * 4:
        raise ValueError("incomplete program")


def run(model, schedules=None):
    from gguf import GGUFReader
    from simulations.packed import compile_program, sha, SHA, WIDTHS

    ref = json.loads((ROOT / "private.json").read_text())
    if not ref["passed"] or sha(model) != SHA or SHA != ref["model"]:
        raise ValueError("input")
    table = {t.name: t for t in GGUFReader(model).tensors}
    code, _ = compile_program(table, 36)
    if sha256(code).hexdigest() != ref["group"]["program"]:
        raise ValueError("program")
    lines = [str(len(table))]
    for t in table.values():
        size = {"Q4_K": 144, "Q6_K": 210, "F32": 4}[t.tensor_type.name]
        lines.append(
            f"{t.data_offset} {t.shape[1] if len(t.shape) > 1 else 1} {t.shape[0]} {size}"
        )
    lines.append(" ".join(map(str, START)))
    widths = dict(WIDTHS, logits=151936)
    results = {}
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        exe = folder / "run.exe"
        program = folder / "program.bin"
        program.write_bytes(code)
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                exe,
            ],
            check=True,
        )
        if schedules is None:
            schedules = {key: plan(key) for key in ("mixed", "suspended")}
        for name, (segments, budget) in schedules.items():
            trace = folder / (name + ".f32")
            log = folder / (name + ".txt")
            schedule = [
                " ".join(map(str, [start, end, len(lanes), *lanes]))
                for start, end, lanes in segments
            ]
            payload = "\n".join([*lines, str(len(segments)), *schedule]) + "\n"
            subprocess.run(
                [exe, model, program, trace, log], input=payload.encode(), check=True
            )
            data = np.fromfile(trace, dtype="<f4").reshape(3, 4, sum(widths.values()))
            if not np.isfinite(data).all():
                raise ValueError("nonfinite")
            entries = read(log)
            expected = list(instructions(segments, ref["group"]["inputs"]))
            got = sum(r[8] for r in entries)
            kv = sum(r[10] for r in entries)
            if entries != expected or got != budget or kv != 10616832:
                raise ValueError("traffic or routing")
            probes = {}
            failures = []
            offset = 0
            for key, width in widths.items():
                probes[key] = [
                    digest(data[:, i, offset : offset + width]) for i in range(4)
                ]
                for i, value in enumerate(probes[key]):
                    if value != ref["lanes"][i]["probes"][key]["isolated"]:
                        failures.append([key, i])
                offset += width
            choices = np.argmax(data[:, :, -151936:], axis=2).T.tolist()
            results[name] = dict(
                schedule=schedule,
                stream=stream(entries),
                instructions=len(entries),
                model_bytes=got,
                kv_bytes=kv,
                words=data.size,
                hashes=probes,
                failures=failures,
                choices=choices,
                greedy_match=choices == ref["group"]["winners"],
            )
            print(
                name,
                len(failures),
                results[name]["greedy_match"],
                file=sys.stderr,
                flush=True,
            )
    return dict(model=SHA, program=ref["group"]["program"], results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("dist/q.gguf"))
    print(json.dumps(run(p.parse_args().model), indent=2, allow_nan=False))
