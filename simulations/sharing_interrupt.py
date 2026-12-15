"""Interrupt the current background group only after a drained transformer layer."""

from collections import Counter
from functools import lru_cache
import argparse
import json
from itertools import product
from simulations.p1_reuse import ARCHIVE, read
from simulations.sharing_study import ROOT, design
from simulations.sharing_service import account, private_ops, matrix_ops, NAMES
from simulations.sharing_tiles import ceil, Machine
from simulations.sharing_admission import select, dispatch

VOCAB = 151936
END = 697
LATE = ((1, 4), (5, 4))
TRANSFER = ((5, 8), (13, 8))


@lru_cache(None)
def layers():
    program = read(ARCHIVE / "stream.txt")[: 3 * END]
    cuts = [0]
    for pc, r in enumerate(program[:END]):
        if r[3:7] == [7, 0, 0, 9]:
            cuts.append(pc + 1 + int(program[pc + 1][3] == 10))
    if len(cuts) != 37 or cuts[-1] != 693:
        raise ValueError("layer boundaries")
    cuts.append(END)
    pieces = []
    regs = {}
    for start, stop in zip(cuts, cuts[1:]):
        private = [[] for _ in range(3)]
        shapes = Counter()
        for pc in range(start, stop):
            for p in range(3):
                pos, _, i, op, d, a, _, _, w, n, kv = program[p * END + pc]
                if (pos, i) != (p, pc):
                    raise ValueError("instruction index")
                if op == 2:
                    if p == 0:
                        shapes[n, regs[a], w // n] += 1
                else:
                    private[p].append((NAMES[op], w, n, kv))
                if n and not p:
                    regs[d] = n
        pieces.append((start, stop, private, shapes))
    return pieces


def scan(h):
    return ceil(4 * VOCAB, h.local) + ceil(VOCAB, h.lanes)


@lru_cache(None)
def breakdown(h, ages):
    parts = []
    total = Counter()
    for start, end, private, shapes in layers():
        m = matrix_ops(h, len(ages), shapes)
        for p in ages:
            m.update(private_ops(h, p, private[p]))
        total.update(m)
        parts.append((start, end, m["matrix"] + m["private"]))
    r = account(h, ages)
    if (
        any(
            total[k] != v
            for k, v in r.items()
            if k not in ("external", "matrix_operand_reads", "cycles")
        )
        or sum(p[2] for p in parts) != r["cycles"]
    ):
        raise ValueError("lost work")
    return parts


def run(h, delay, period=0, switch=4096, trace=False):
    if period not in (0, 1, 4, 12, 36) or switch < 0:
        raise ValueError("boundary")

    def service(ages):
        return account(h, ages)["cycles"] + len(ages) * scan(h)

    first = dispatch(1) + account(h, (0,))["cycles"]
    arrival = first * delay[0] // delay[1]
    ready = [arrival, 0, 0, 0]
    finished = [[] for _ in ready]
    counters = Counter()
    log = []
    suspended = None

    def charge(kind, cycles, **extra):
        if cycles <= 0:
            raise ValueError("free event")
        if trace:
            log.append(
                dict(kind=kind, start=sum(counters.values()), cycles=cycles, **extra)
            )
        counters[kind] += cycles

    def enter(lanes, assess):
        charge("dispatch", dispatch(len(lanes), assess), lanes=lanes, checks=assess)

    def complete(lanes):
        charge("scan", len(lanes) * scan(h), lanes=lanes)
        for i in lanes:
            ready[i] = sum(counters.values())
            finished[i].append(ready[i])

    def priority():
        for p in range(3):
            enter([0], 1)
            charge("execution", account(h, (p,))["cycles"], lanes=[0], pc=[0, END])
            complete([0])

    model = kv = macs = ops = 0
    while sum(map(len, finished)) < 12:
        t = sum(counters.values())
        queue = sorted(
            (i for i in range(4) if ready[i] <= t and len(finished[i]) < 3),
            key=lambda i: (i != 0, ready[i], i),
        )
        positions = list(map(len, finished))
        if h.mode == "isolated":
            n, checks = 1, 0
        else:
            n, checks, _ = select("guard", queue, positions, service, 2)
        lanes = queue[:n]
        ages = tuple(positions[i] for i in lanes)
        enter(lanes, checks)
        a = account(h, ages)
        model += a["model"]
        kv += a["kv_read"] + a["kv_write"]
        macs += a["macs"]
        ops += a["ops"]
        if period and 0 not in lanes:
            start = cost = 0
            for index, (_, end, cycles) in enumerate(breakdown(h, ages), 1):
                cost += cycles
                if end != END and index % period:
                    continue
                charge("execution", cost, lanes=lanes, pc=[start, end])
                start, cost = end, 0
                if end == END:
                    continue
                charge("poll", 32)
                if not finished[0] and arrival <= sum(counters.values()):
                    suspended = end
                    saved_lanes = n
                    fee = switch + ceil(64 * n, h.local)
                    charge("save", fee, lanes=lanes)
                    priority()
                    for p in range(3):
                        row = account(h, (p,))
                        model += row["model"]
                        kv += row["kv_read"] + row["kv_write"]
                        macs += row["macs"]
                        ops += row["ops"]
                    charge("restore", fee, lanes=lanes)
        else:
            charge("execution", a["cycles"], lanes=lanes, pc=[0, END])
        complete(lanes)
    if (ops, macs, kv) != (8364, 48274341888, 10616832):
        raise ValueError("lost work")
    a, b, c = finished[0]
    return dict(
        makespan=sum(counters.values()),
        completion=finished,
        intervals=[a - arrival, b - a, c - b],
        arrival=arrival,
        suspended=suspended,
        cycles=dict(counters),
        model=model,
        kv=kv,
        log=log,
        scan_bytes=12 * 4 * VOCAB,
        descriptor_bytes=(0 if suspended is None else 128 * saved_lanes),
    )


def study(transfer=False):
    cases = []
    examples = []
    for bus, delay in product((8, 16, 32, 64), TRANSFER if transfer else LATE):
        solo = run(Machine("isolated", bus, rows=8), delay)
        for mode, store in [
            ("packed", 128),
            ("decoded", 128),
            ("decoded", 512),
            ("decoded", 2048),
        ]:
            h = Machine(mode, bus, store=store, rows=8)
            base = run(h, delay)
            for period, switch in product((1, 4, 12, 36), (256, 4096, 65536)):
                primary = (period, switch) == (4, 4096)
                result = run(h, delay, period, switch, trace=primary)
                if primary:
                    examples.append(
                        dict(
                            bus=bus,
                            delay=list(delay),
                            organization=design(mode, store),
                            events=result.pop("log"),
                        )
                    )
                else:
                    result.pop("log")
                first = result["intervals"][0]
                cases.append(
                    dict(
                        bus=bus,
                        delay=list(delay),
                        organization=design(mode, store),
                        period=period,
                        switch=switch,
                        baseline=base,
                        isolated=solo,
                        **result,
                        win=first < base["intervals"][0]
                        and 100 * result["makespan"] <= 105 * base["makespan"],
                        protected=all(
                            100 * a <= 105 * b
                            for a, b in zip(
                                result["intervals"], solo["intervals"], strict=True
                            )
                        ),
                    )
                )
    primary = [r for r in cases if r["period"] == 4 and r["switch"] == 4096]
    return dict(
        transfer=transfer,
        cases=cases,
        examples=examples,
        wins=sum(r["win"] for r in primary),
        protected=sum(r["protected"] for r in primary),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = study(args.transfer)
    if args.check:
        path = ROOT / ("transfer.json" if args.transfer else "interrupt.json")
        if result != json.loads(path.read_text()):
            raise ValueError("interrupt drift")
        print(result["wins"], result["protected"])
    else:
        print(json.dumps(result, separators=(",", ":")))
