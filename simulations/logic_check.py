"""Optional Yosys generic-logic probe. No process library or area conversion."""

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

SOURCE = Path(__file__).with_name("logic") / "stream_control.v"


def run():
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not tool:
        raise RuntimeError("install optional yowasp-yosys or provide yosys")
    version = subprocess.check_output([tool, "-V"], text=True).split(" (")[0].strip()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)

        def yosys(script):
            return subprocess.run(
                [tool, "-Q", "-T", "-p", script],
                cwd=path,
                capture_output=True,
                text=True,
                timeout=180,
            )

        def synth(top):
            r = yosys(
                f"read_verilog input.v; synth -top {top} -noabc; check -assert; write_json output.json"
            )
            if r.returncode:
                raise RuntimeError(r.stderr)
            cells = json.loads((path / "output.json").read_text())["modules"][top][
                "cells"
            ]
            return Counter(x["type"] for x in cells.values())

        src = path / "input.v"
        src.write_text("module reference(input a,b,output y); assign y=a&b; endmodule")
        if synth("reference") != Counter({"$_AND_": 1}):
            raise ValueError("reference mapping")
        code = SOURCE.read_text()
        src.write_text(code)
        proof = "read_verilog -DPROOF input.v; prep -top monitor -flatten; sat -seq 12 -set-at 1 reset 1 -prove violation 0 -verify"
        r = yosys(proof)
        if r.returncode or "SUCCESS!" not in r.stdout:
            raise RuntimeError(r.stderr + r.stdout[-300:])
        # Establish reset, closure under one transition and output correctness.
        prep = "read_verilog -DPROOF input.v; prep -top monitor -flatten; "
        for rule in (
            "-seq 2 -set-at 1 reset 1 -prove-skip 1 -prove invariant 1",
            "-seq 2 -set-at 1 invariant 1 -prove-skip 1 -prove invariant 1",
            "-seq 1 -set-at 1 invariant 1 -prove violation 0",
        ):
            r = yosys(prep + "sat " + rule + " -verify")
            if r.returncode or "SUCCESS!" not in r.stdout:
                raise RuntimeError(r.stderr + r.stdout[-300:])
        cells = synth("stream_control")
        src.write_text(code.replace("valid && ready", "valid"))
        r = yosys(proof)
        if not r.returncode or "proof did fail" not in r.stderr:
            raise RuntimeError("stall mutation escaped: " + r.stderr)
    return dict(
        tool=version,
        reset_first=True,
        bounded_steps=12,
        induction=True,
        stall_mutation_detected=True,
        reference_and=1,
        cells=dict(sorted(cells.items())),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
