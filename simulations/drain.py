"""P1 synthesized controller driving behavioral banks and FP32 beats."""

from pathlib import Path
import hashlib
import json
import numpy as np
from gguf import GGUFReader, dequantize
from benchmarks.paired import SHA, sha
from simulations.row_control import Machine, synthesize


def tree(products):
    while products.shape[-1] > 1:
        products = products[..., ::2] + products[..., 1::2]
    return products[..., 0]


def replay(machine, state, tensor, x, r, next_r, stalled, shadow=None, hold="none"):
    blocks = x.size // 256
    stride = tensor.data.shape[-1] // blocks
    raw = tensor.data[:16].reshape(16, blocks, stride)
    reference = dequantize(tensor.data[:16], tensor.tensor_type)
    sums = tree((reference * x).reshape(16, -1, 128))
    target = np.zeros(16, dtype="f")
    for col in sums.T:
        target += col
    source = [
        raw[b + i, k].tobytes()[part : part + 128]
        for b in range(0, 16, r)
        for k in range(blocks)
        for i in range(r)
        for part in (0, 128)
    ]
    expected = [
        (b + i, k) for b in range(0, 16, r) for k in range(2 * blocks) for i in range(r)
    ]
    banks = {}
    result = np.zeros_like(target)
    count = issued = received = payload = 0
    ready = [0] * 16
    pending = {}
    beat = None
    valid = False
    active = 0
    remaining = 17
    for t in range(10000):
        freeze = hold == "periodic" and t % 9 in (2, 3, 4)
        if (
            hold == "final"
            and issued == len(expected)
            and len(pending) == 1
            and active in pending
            and remaining
        ):
            freeze = True
            remaining -= 1
        retiring = not freeze and active in pending
        if retiring:
            row, total = pending.pop(active)
            result[row] += total
        request = count == len(source)
        idle = beat is None and not pending
        valid = valid or (not request and (not stalled or t % 7 not in (2, 3)))
        take = (
            beat is not None
            and not freeze
            and active >= ready[beat[0]]
            and (not stalled or t % 11 not in (1, 2, 3))
        )
        accept = beat is None or take
        out, state = machine.step(
            state, 0, int(next_r == 8), int(valid), int(accept), int(request), int(idle)
        )
        if shadow is not None:
            checked, shadow[1] = shadow[0].step(
                shadow[1],
                0,
                int(next_r == 8),
                int(valid),
                int(not stalled or t % 11 not in (1, 2, 3)),
                int(request),
                last_column=x.size // 128 - 1,
                advance=int(not freeze),
            )
            if (
                checked[:9] != out
                or checked[9:11] != (accept, take)
                or checked[14] != idle
            ):
                raise ArithmeticError("control")
            if checked[13] != retiring:
                raise ArithmeticError("retirement")
            if take:
                if checked[11:13] != beat[:2]:
                    raise ArithmeticError("issue address")
                beat = (*checked[11:13], beat[2])
            out = checked[:9]
        ir, ov, wb, wl, part, rb, rl, half, ack = out
        if ack != int(request and not banks and idle):
            raise AssertionError("drain")
        if ack:
            if issued != len(expected) or received != issued or payload != raw.nbytes:
                raise ArithmeticError("coverage")
            np.testing.assert_array_equal(result.view("u4"), target.view("u4"))
            return state, dict(
                rows=r,
                format=tensor.tensor_type.name,
                stalled=stalled,
                cycles=t + 1,
                beats=issued,
                packed_bytes=payload,
                output_sha256=hashlib.sha256(result.tobytes()).hexdigest(),
            )
        if take:
            row, k, weights = beat
            if (row, k) != expected[issued]:
                raise ArithmeticError("tag")
            if issued % r == 0:
                activation_tag = k
                activation = x[k * 128 : (k + 1) * 128].copy()
            if activation_tag != k:
                raise ArithmeticError("activation")
            pending[active + 12] = (row, tree(weights * activation))
            ready[row] = active + 4
            issued += 1
            beat = None
        if valid and ir:
            if ov and accept and wb == rb:
                raise ArithmeticError("port")
            if (wb, wl, part) != (count // (2 * r) % 2, count // 2 % r, count % 2):
                raise ArithmeticError("write address")
            chunk = source[count]
            key = (wb, wl)
            if not part and key in banks:
                raise ArithmeticError("overwrite")
            banks[key] = (banks[key] if part else b"") + chunk
            payload += len(chunk)
            count += 1
            valid = False
        if ov and accept:
            group = received // (2 * r)
            row = group // blocks * r + rl
            k = group % blocks * 2 + half
            if rb != group % 2 or (row, k) != expected[received]:
                raise ArithmeticError("read address")
            data = banks[rb, rl]
            if rl != row % r or half != k % 2 or data != raw[row, k // 2].tobytes():
                raise ArithmeticError("payload")
            decoded = dequantize(
                np.frombuffer(data, "u1").reshape(1, -1), tensor.tensor_type
            )
            beat = (row, k, decoded.reshape(2, 128)[half])
            if half:
                del banks[rb, rl]
            received += 1
        active += int(not freeze)
    raise TimeoutError("tile")


def fixture(model):
    if sha(model) != SHA:
        raise ValueError("model")
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    emb = tensors["token_embd.weight"]
    x = dequantize(emb.data[1000:1001], emb.tensor_type)[0]
    x = (
        x
        / np.sqrt(np.mean(x * x) + np.float32(1e-6))
        * tensors["blk.0.attn_norm.weight"].data
    )
    q, v = [tensors[f"blk.0.attn_{name}.weight"] for name in ("q", "v")]
    return x, q, v


def run(model=Path("dist/q.gguf")):
    x, q, v = fixture(model)
    rows = []
    for mutant in (False, True):
        m = Machine(synthesize(0, drain=True, ignore_idle=mutant))
        for stalled in (False, True):
            _, state = m.step((0,) * len(m.regs), 1, 0, 0, 0)
            for tensor, r, nxt in ((q, 4, 8), (v, 8, 4), (q, 4, 4)):
                try:
                    state, row = replay(m, state, tensor, x, r, nxt, stalled)
                except AssertionError as exc:
                    if mutant and str(exc) == "drain":
                        return dict(model=SHA, mutation_rejected=True, rows=rows)
                    raise
                if not mutant:
                    rows.append(row)
    raise AssertionError("mutation survived")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
