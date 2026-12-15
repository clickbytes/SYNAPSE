"""Co-simulate the joined synthesized P1 controls and tagged payloads."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from simulations.vector_store import Store
from simulations.joint import Delivery
from simulations.request_enable import (
    ROOT,
    load,
    simulate,
    Hardware,
    replay,
    cycles,
    network,
)


def build(r, b, mutant=False, *, compact=False, turnover=False):
    if (compact and (r, b) != (8, 64)) or (turnover and not compact):
        raise ValueError("compact geometry")
    tool = shutil.which("yowasp-yosys") or shutil.which("yosys")
    folder = Path(__file__).with_name("logic")
    source = "\n".join(
        (folder / (p + ".v")).read_text()
        for p in (
            "vector_store",
            "compact" if compact else "row_control",
            "stage_enable",
            "joined",
        )
    )
    if turnover:
        source = "`define TURNOVER\n" + source
    if mutant:
        source = source.replace(
            "consume = issue;", "consume = activations && allow_issue && move[0];"
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "input.v").write_text(source)
        script = f"read_verilog input.v; chparam -set R {r} -set B {b} joined; synth -flatten -top joined -noabc; check -assert; write_json output.json"
        subprocess.run([tool, "-q", "-p", script], cwd=path, check=True, timeout=180)
        net = json.loads((path / "output.json").read_text())["modules"]["joined"]
        net["cells"] = {
            k: c for k, c in net["cells"].items() if c["type"] != "$scopeinfo"
        }
        return Store(net, b)


def step(store, state, reset, valid, activation, allow, sink):
    m = store.m
    pins = {"0": 0, "1": 1}
    for reg, v in zip(m.regs, state, strict=True):
        pins[reg["Q"]] = v
    for name, value in zip(
        ("reset", "in_valid", "act_valid", "allow_issue", "sink"),
        (reset, valid, activation, allow, sink),
    ):
        pins[m.ports[name][0]] = int(value)
    return m.evaluate(
        pins,
        "in_ready act_ready wr_bank wr_lane wr_part rd_bank rd_lane rd_half capture issue consume complete bank writes move".split(),
    )


def tile(store, r, b, width, stalled):
    return sequence(store, r, b, width, stalled, 1, "drain")["boundaries"][0]


def sequence(store, r, b, width, stalled, tiles, policy, clock=step):
    if (
        policy not in ("drain", "activation", "both")
        or tiles < 1
        or width <= 0
        or width % 256
    ):
        raise ValueError("invalid sequence")
    _, state = step(store, store.zero, 1, 0, 0, 0, 0)
    per_tile = width // 8
    count = per_tile * tiles
    boundaries = []
    ahead_weights = ahead_chunks = 0
    n = 512 // b
    chunks = count // r * n
    weights = {}
    vectors = {}
    flight = [None] * 12
    sent = loaded = captured = issued = retired = 0
    offer = False
    forward = None
    for t in range(10 * count):
        limit = (len(boundaries) + 1) * per_tile
        can_send = sent < (count if policy == "both" else limit)
        act_valid = loaded < (chunks if policy != "drain" else limit // r * n)
        offer = offer or (can_send and (not stalled or t % 7 not in (2, 3)))
        allow = not stalled or t % 11 not in (1, 2, 3)
        sink = t % 9 not in (2, 3, 4)
        outputs, state = clock(store, state, 0, offer, act_valid, allow, sink)
        (
            ready,
            ar,
            wb,
            wl,
            part,
            rb,
            rl,
            half,
            cap,
            issue,
            consume,
            complete,
            bank,
            writes,
            move,
        ) = outputs
        # Independently derive movable prefix from the furthest empty
        # reduction stage when a live result is blocked at retirement.
        expected_move = 4095
        if not sink and flight[-1] is not None:
            prefix = max((i + 1 for i in range(8) if flight[i] is None), default=0)
            expected_move = (1 << prefix) - 1
        if move != expected_move:
            raise ArithmeticError("stage enables")
        if consume != issue:
            raise ArithmeticError("unpaired consumption")
        if complete != int(sink and flight[-1] is not None):
            raise ArithmeticError("retire")
        if complete:
            if flight[-1] != retired:
                raise ArithmeticError("order")
            retired += 1
            if retired % per_tile == 0:
                boundaries.append(t + 1)
        for i in reversed(range(12)):
            if move >> i & 1:
                flight[i] = flight[i - 1] if i else (forward if issue else None)
        if issue:
            if not allow or forward != issued or not move & 1:
                raise ArithmeticError("issue")
            for j in range(n):
                if vectors.get((bank, j)) != (issued // r, j):
                    raise ArithmeticError("activation")
                if issued % r == r - 1:
                    del vectors[bank, j]
            forward = None
            issued += 1
        if cap:
            if forward is not None or (rl, half) != (captured % r, captured // r % 2):
                raise ArithmeticError("capture")
            for j in range(2):
                if weights[rb, rl, j] != captured // (2 * r):
                    raise ArithmeticError("weight")
                if half:
                    del weights[rb, rl, j]
            forward = captured
            captured += 1
        if offer and ready:
            if (
                (wb, wl, part) in weights
                or (cap and rb == wb)
                or (wl, part) != (sent // 2 % r, sent % 2)
            ):
                raise ArithmeticError("write")
            weights[wb, wl, part] = sent // (2 * r)
            ahead_weights += int(sent >= limit)
            sent += 1
            offer = False
        if act_valid and ar:
            idx = loaded % (2 * n)
            key = divmod(idx, n)
            if writes != 1 << idx or key in vectors or (issue and key[0] == bank):
                raise ArithmeticError("vector write")
            vectors[key] = divmod(loaded, n)
            ahead_chunks += int(loaded >= limit // r * n)
            loaded += 1
        elif writes:
            raise ArithmeticError("unexpected write")
        if issued - retired != sum(x is not None for x in flight):
            raise ArithmeticError("conservation")
        if retired == count:
            if not (
                sent == captured == issued == count
                and loaded == chunks
                and not vectors
                and not weights
            ):
                raise ArithmeticError("drain")
            return dict(
                boundaries=boundaries,
                cycles=t + 2,
                early_weight_beats=ahead_weights,
                early_activation_chunks=ahead_chunks,
            )
    raise TimeoutError("tile")


def run():
    stream, events, _ = load()
    baseline = simulate(stream, Hardware())
    prior = json.loads((ROOT / "joint.json").read_text())["rows"]
    table = network(1)[1]
    designs = []
    for r, b in ((4, 64), (4, 128), (8, 64)):
        store = build(r, b)
        services = []
        for stalled in (False, True):
            service = {}
            for w in (2560, 4096, 9728):
                duration = tile(store, r, b, w, stalled)
                if duration != cycles(
                    r,
                    table,
                    stalled,
                    0,
                    0,
                    0,
                    beats=w // 8,
                    activation=Delivery(r, b, w // 8),
                ):
                    raise ArithmeticError("service")
                service[w] = duration
            services.append(service)
        totals = []
        for bus in (32, 64, 128):
            (ref,) = [
                x
                for x in prior
                if (x["policy"], x["r"], x["path"], x["bus"]) == ("elastic", r, b, bus)
            ]
            pair = [replay(stream, events, baseline, bus, s) for s in services]
            if [sum(p) for p in pair] != ref["total"] or [p[-1] for p in pair] != ref[
                "decode"
            ]:
                raise ArithmeticError("request")
            totals.append(ref["total"])
        designs.append(
            dict(
                r=r,
                b=b,
                control_regs=len(store.m.regs),
                control_logic=len(store.m.gates),
                service=services,
                total=totals,
            )
        )
    try:
        tile(build(4, 128, True), 4, 128, 2560, False)
    except ArithmeticError as exc:
        if str(exc) != "unpaired consumption":
            raise
    else:
        raise AssertionError("mutation survived")
    return dict(
        designs=designs, payload_regs=8192, output_muxes=4096, mutation_rejected=True
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
