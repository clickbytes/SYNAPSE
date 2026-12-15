"""Cycle lockstep between synthesized issue control and C-0106."""

import json
from pathlib import Path
from simulations.row_control import Machine, synthesize
from simulations.drain import fixture, replay


def reset(m, r):
    return m.step((0,) * len(m.regs), 1, int(r == 8), 0, 0)[1]


def synthetic(m, width, r):
    state = reset(m, r)
    expected = [
        (base + i, k)
        for base in range(0, 16, r)
        for k in range(width // 128)
        for i in range(r)
    ]
    sent = issued = 0
    due = set()
    for t in range(10000):
        done = sent == len(expected)
        ready = int(t % 13 not in (0, 1, 6))
        out, state = m.step(
            state,
            0,
            int(r == 4),
            int(not done),
            ready,
            int(done),
            last_column=width // 128 - 1,
        )
        if out[13] != (t in due):
            raise ArithmeticError("retirement")
        due.discard(t)
        if out[10]:
            if not ready or out[11:13] != expected[issued]:
                raise ArithmeticError("address")
            issued += 1
            due.add(t + 12)
        if out[8] != int(done and issued == len(expected) and not due):
            raise ArithmeticError("ack")
        if out[8]:
            return dict(width=width, r=r, issues=issued, cycles=t + 1)
        sent += int(not done and out[0])
    raise TimeoutError("synthetic")


def run():
    old = Machine(synthesize(0, drain=True))
    m = Machine(synthesize(0, issue=True))
    tests = [synthetic(m, w, r) for w in (2560, 4096, 9728) for r in (4, 8)]
    try:
        synthetic(Machine(synthesize(0, issue=True, early=True)), 2560, 4)
    except ArithmeticError as exc:
        if str(exc) != "retirement":
            raise
    else:
        raise AssertionError("early retirement accepted")
    x, q, v = fixture(Path("dist/q.gguf"))
    rows = []
    for stalled in (False, True):
        state = reset(old, 4)
        shadow = [m, reset(m, 4)]
        for tensor, r, nxt in ((q, 4, 8), (v, 8, 4), (q, 4, 4)):
            state, row = replay(old, state, tensor, x, r, nxt, stalled, shadow)
            rows.append(row)
    if rows != json.loads(Path("experiments/phase2/drain.json").read_text())["rows"]:
        raise ArithmeticError("receipt")
    return dict(
        cells=[dict(registers=len(d.regs), logic=len(d.gates)) for d in (old, m)],
        synthetic=tests,
        mutation_rejected=True,
        matched_cycles=sum(row["cycles"] for row in rows),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
