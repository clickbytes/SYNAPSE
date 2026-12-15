"""Replay globally paused arithmetic against the frozen P1 tile receipts."""

from pathlib import Path
import json
from simulations.row_control import Machine, synthesize
from simulations.issue import reset
from simulations.drain import replay, fixture


def run():
    x, q, v = fixture(Path("dist/q.gguf"))
    old = Machine(synthesize(0, drain=True))
    fixed = Machine(synthesize(0, issue=True))
    held = Machine(synthesize(0, hold=True))
    reference = json.loads(Path("experiments/phase2/drain.json").read_text())["rows"]
    rows = []
    for hold in ("none", "periodic", "final"):
        for stalled in (False, True):
            state = reset(old, 4)
            shadow = [held, reset(held, 4)]
            for index, (tensor, r, nxt) in enumerate(((q, 4, 8), (v, 8, 4), (q, 4, 4))):
                state, row = replay(
                    old, state, tensor, x, r, nxt, stalled, shadow, hold
                )
                baseline = reference[3 * int(stalled) + index]
                if dict(row, cycles=baseline["cycles"]) != baseline:
                    raise ArithmeticError("payload drift")
                delta = row["cycles"] - baseline["cycles"]
                if hold != "periodic" and delta != (17 if hold == "final" else 0):
                    raise ArithmeticError("cycle drift")
                rows.append(
                    dict(
                        hold=hold,
                        stalled=stalled,
                        r=r,
                        cycles=row["cycles"],
                        extra=delta,
                    )
                )
    mutant = Machine(synthesize(0, hold=True, drop=True))
    try:
        replay(
            old, reset(old, 4), q, x, 4, 8, False, [mutant, reset(mutant, 4)], "final"
        )
    except ArithmeticError as exc:
        if str(exc) != "control":
            raise
    else:
        raise AssertionError("dropped result undetected")
    return dict(
        cells={
            name: dict(registers=len(m.regs), logic=len(m.gates))
            for name, m in [("fixed", fixed), ("hold", held)]
        },
        mutation_rejected=True,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
