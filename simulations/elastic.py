"""Behavioral FP32 arithmetic stages behind synthesized P1 packed banks."""

import hashlib
import json
from pathlib import Path
import numpy as np
from gguf import dequantize
from simulations.drain import fixture
from simulations.row_control import Machine, synthesize
from simulations.issue import reset

ROOT = Path("experiments/phase2")


def enables(policy, valid, sink):
    if policy not in ("global", "occupied", "elastic") or len(valid) != 12:
        raise ValueError("configuration")
    enable = [sink or (policy != "global" and not valid[-1])] * 12
    if policy == "elastic":
        for i in reversed(range(8)):
            enable[i] = not valid[i] or enable[i + 1]
    return enable


def replay(m, state, tensor, x, r, nxt, stalled, policy):
    blocks = x.size // 256
    raw = tensor.data[:16].reshape(16, blocks, -1)
    source = [
        raw[b + i, k].tobytes()[p : p + 128]
        for b in range(0, 16, r)
        for k in range(blocks)
        for i in range(r)
        for p in (0, 128)
    ]
    order = [
        (b + i, k) for b in range(0, 16, r) for k in range(blocks * 2) for i in range(r)
    ]
    pipe = [None] * 12
    result = np.zeros(16, dtype="f")
    next_add = [0] * 16
    banks = {}
    beat = None
    valid = False
    sent = seen = issued = retired = steps = peak = 0
    for t in range(10000):
        sink = t % 9 not in (2, 3, 4)
        move = enables(policy, [v is not None for v in pipe], sink)
        if sink and pipe[-1] is not None:
            row, col, value = pipe[-1]
            if (row, col) != order[retired]:
                raise ArithmeticError("retirement order")
            result[row] = value
            retired += 1
        take = beat is not None and move[0] and (not stalled or t % 11 not in (1, 2, 3))
        accept = beat is None or take
        request = sent == len(source)
        idle = (
            beat is None
            and not any(v is not None for v in pipe[:-1])
            and (sink or pipe[-1] is None)
        )
        valid = valid or (not request and (not stalled or t % 7 not in (2, 3)))
        out, state = m.step(
            state, 0, int(nxt == 8), int(valid), int(accept), int(request), int(idle)
        )
        ir, ov, wb, wl, part, rb, rl, half, ack = out
        if ack != int(request and retired == len(order)):
            raise ArithmeticError("drain")
        if ack:
            if banks or not (retired == issued == seen == sent):
                raise ArithmeticError("coverage")
            return state, dict(
                cycles=t + 1,
                peak=peak,
                output_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
            )
        # Reverse traversal observes the old upstream stage even on simultaneous moves.
        for i in range(11, 0, -1):
            if not move[i]:
                continue
            item = pipe[i - 1]
            if item is not None:
                row, col, v = item
                if i < 8:
                    v = v[::2] + v[1::2]
                elif i == 8:
                    if steps < next_add[row]:
                        raise ArithmeticError("accumulator hazard")
                    next_add[row] = steps + 4
                    v = result[row] + v[0]
                item = (row, col, v)
            pipe[i] = item
        steps += int(move[8])
        if move[0]:
            pipe[0] = None
        if take:
            row, col, w = beat
            if (row, col) != order[issued]:
                raise ArithmeticError("issue order")
            pipe[0] = (row, col, w * x[128 * col : 128 * (col + 1)])
            beat = None
            issued += 1
        occupancy = sum(v is not None for v in pipe)
        if occupancy != issued - retired:
            raise ArithmeticError("conservation")
        peak = max(peak, occupancy)
        if valid and ir:
            banks[wb, wl] = (banks[wb, wl] if part else b"") + source[sent]
            sent += 1
            valid = False
        if ov and accept:
            row, col = order[seen]
            data = banks[rb, rl]
            if data != raw[row, col // 2].tobytes() or half != col % 2 or rl != row % r:
                raise ArithmeticError("packed data")
            w = dequantize(np.frombuffer(data, "u1").reshape(1, -1), tensor.tensor_type)
            beat = (row, col, w.reshape(2, 128)[half])
            if half:
                del banks[rb, rl]
            seen += 1
    raise TimeoutError("tile")


def run():
    x, q, v = fixture(Path("dist/q.gguf"))
    m = Machine(synthesize(0, drain=True))
    base = json.loads((ROOT / "drain.json").read_text())["rows"]
    prior = [
        a["cycles"]
        for a in json.loads((ROOT / "hold.json").read_text())["rows"]
        if a["hold"] == "periodic"
    ]
    rows = []
    for policy in ("global", "occupied", "elastic"):
        for stalled in (False, True):
            state = reset(m, 4)
            for i, (tensor, r, nxt) in enumerate(((q, 4, 8), (v, 8, 4), (q, 4, 4))):
                state, row = replay(m, state, tensor, x, r, nxt, stalled, policy)
                idx = i + 3 * int(stalled)
                if row["output_sha256"] != base[idx]["output_sha256"] or (
                    policy == "global" and row["cycles"] != prior[idx]
                ):
                    raise ArithmeticError("receipt mismatch")
                rows.append(dict(policy=policy, stalled=stalled, r=r, **row))
    return dict(payload_bits=32 * (sum(128 >> i for i in range(8)) + 4), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
