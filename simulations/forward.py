"""Integrated packed and activation payload replay at the issue boundary."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from simulations.cell_area import ROOT, forward_source, mapped, library
from simulations.row_control import Machine

DESIGNS = ((4, 128), (8, 64))


def build(r, b, mutant, *, ablate=False, ingress=False):
    source = forward_source(r, b, ablate=ablate, ingress=ingress)
    if mutant and ingress:
        source = source.replace("if(in_ready && in_valid) held", "if(in_valid) held")
    elif mutant:
        source = source.replace(
            "forwarded <= block;",
            "forwarded <= collision ? {block[1679:1024],payload} : block;",
        )
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "design.v").write_text(source)
        script = f"read_verilog design.v; chparam -set R {r} -set B {b} forward; synth -flatten -top forward -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=240)
        net = json.loads((path / "output.json").read_text())["modules"]["forward"]
    net["cells"] = {k: c for k, c in net["cells"].items() if c["type"] != "$scopeinfo"}
    m = Machine(net)
    for name in ("rd_half", "wr_part"):
        m.ports[name] = net["netnames"][("core." if ingress else "") + name]["bits"]
    return m


def replay(r, b, mutant=False, *, ablate=False, ingress=False):
    m = build(r, b, mutant, ablate=ablate, ingress=ingress)
    state = (0,) * len(m.regs)
    sent = loaded = issued = done = collisions = 0

    def pattern(i, n):
        return int.from_bytes(
            bytes((i * 37 + j * 13) % 256 for j in range(n)), "little"
        )

    blocks = [pattern(i, 210) for i in range(32)]
    vectors = [pattern(i + 64, 512) for i in range(64 // r)]
    parts = 512 // b
    for t in range(-1, 500):
        v = {"0": 0, "1": 1}
        for reg, x in zip(m.regs, state, strict=True):
            v[reg["Q"]] = x
        valid = sent < 64
        active = loaded < len(vectors) * parts
        inputs = dict(
            reset=int(t < 0),
            in_valid=valid,
            act_valid=active,
            allow_issue=t >= 24 and t % 11 not in (1, 2, 3),
            sink=t % 9 not in (2, 3, 4),
            payload=blocks[sent // 2] >> (1024 * (sent % 2)) if valid else 0,
            chunk=vectors[loaded // parts] >> (8 * b * (loaded % parts))
            if active
            else 0,
        )
        for k, x in inputs.items():
            for i, pin in enumerate(m.ports[k]):
                v[pin] = (x >> i) & 1
        outputs, state = m.evaluate(
            v,
            "in_ready act_ready issue complete collision rd_half wr_part forwarded high vector_out".split(),
        )
        ready, ar, issue, complete, collision, rd, wr, data, high, vector = outputs
        if collision:
            if r != 8 or not rd or wr:
                raise ArithmeticError("collision")
            collisions += 1
        if issue:
            group, lane = divmod(issued, 2 * r)
            if data != blocks[group * r + lane % r] or high != lane // r:
                raise ArithmeticError("forwarded block")
            if vector != vectors[issued // r]:
                raise ArithmeticError("activation")
            issued += 1
        sent += valid and ready
        loaded += active and ar
        done += complete
        if done > issued:
            raise ArithmeticError("early completion")
        if done == 64:
            if (
                sent != 64
                or issued != 64
                or loaded != 64
                or ((r == 8 and not ablate) != bool(collisions))
            ):
                raise ArithmeticError("coverage")
            return dict(
                r=r, b=b, cycles=t + 1, issued=issued, done=done, collisions=collisions
            )
    raise ArithmeticError("timeout")


def run(lib):
    areas = library(lib)
    return report(
        [replay(*d) for d in DESIGNS],
        [mapped(lib, areas, "forward", *d) for d in DESIGNS],
    )


def report(traces, areas):
    rows = json.loads((ROOT / "phase-margin.json").read_text())["rows"]
    a, b = [x["area"] for x in areas]
    ratios = [x * a / (y * b) for _, _, _, x, y in rows]
    return dict(
        traces=traces,
        mapping=areas,
        wins=sum(q > 1 for q in ratios),
        pairs=len(rows),
        relative=[min(ratios), max(ratios)],
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
