"""P1 causal boundary scheduling. Only the common suffix may share weights."""

import json
from simulations.dispatch import S, B, COST, ROOT, fixtures
from simulations.p1_groups import load, Hardware, ceil, matrix_cycles


def boundaries():
    stream, events, _ = load()
    h = Hardware()
    regs = {}
    costs = []
    at_exit = False
    serial = paired = weights = shared = 0
    for row, event in zip(stream, events, strict=True):
        pos, pc, op, d, a, b, w, n, kv = row
        if pos != 1:
            continue
        # Skip the first block's output probe after the FFN residual.
        if at_exit and op != "TRACE":
            if op != "NORM" or a != 0:
                raise ValueError("unexpected layer exit")
            at_exit = False
            costs.append(
                dict(
                    layer=len(costs) + 1,
                    next_pc=pc,
                    serial=serial,
                    paired=paired,
                    weight=weights,
                    shared=shared,
                )
            )
        cost = event[4] - event[3]
        serial += cost
        weights += w
        if op == "MATVEC":
            width = regs[a]
            paired += 2 * (1 + ceil(width * 4, h.local)) + matrix_cycles(
                n, width, w // n, h, lanes=2
            )
            shared += w
        else:
            paired += 2 * cost
            shared += 2 * w
        if n:
            regs[d] = n
        if op == "ADD" and d == 0 and b == 9:
            at_exit = True
    if (len(costs), serial, paired, 2 * weights, shared) != (
        36,
        S,
        B,
        COST["serial_feedback_bytes"],
        COST["lockstep_feedback_bytes"],
    ):
        raise ValueError("inconsistent full schedule")
    return costs


def join(gap, penalty, points):
    if type(gap) is not int or gap < 0 or type(penalty) is not int or penalty < 0:
        raise ValueError("negative or nonintegral event")
    if gap == 0:
        first = last = B
        model = COST["lockstep_feedback_bytes"]
        layer = 0
    else:
        boundary = next((x for x in points if x["serial"] >= gap), None)
        if boundary is None:
            first = S
            last = max(S, gap) + S
            model = COST["serial_feedback_bytes"]
            layer = None
        else:
            layer = boundary["layer"]
            first = last = 2 * (boundary["serial"] + penalty) + B - boundary["paired"]
            model = (
                2 * boundary["weight"]
                + COST["lockstep_feedback_bytes"]
                - boundary["shared"]
            )
    return dict(
        gap=gap,
        penalty=penalty,
        layer=layer,
        first=first,
        last=last,
        response_sum=first + last - gap,
        model_bytes=model,
    )


def study():
    points = boundaries()
    controls = {
        x["name"]: x["runs"]
        for x in json.loads((ROOT / "dispatch.json").read_text())
        if not x["overhead"]
    }
    rows = []
    for name, times in fixtures():
        if len(times) != 2:
            continue
        for switch in (0, S // 100):
            row = join(times[1], switch, points)
            for policy in ("ready", "bounded"):
                row[policy + "_delta"] = {
                    k: row[k] - controls[name][policy][k]
                    for k in ("response_sum", "first", "last", "model_bytes")
                }
            rows.append(row)
    return dict(boundaries=points, rows=rows)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
