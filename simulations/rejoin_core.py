"""Interrupt once, execute a private prefix or rejoin private streams at a layer."""

from collections import Counter
from functools import lru_cache
from itertools import product
from simulations.sharing_interrupt import scan, layers, END
from simulations.sharing_admission import select, dispatch
from simulations.sharing_tiles import Machine, ceil
from simulations.sharing_service import account, matrix_ops, private_ops, storage

ACTIONS = "FSRJ"
STORES = (0, 128, 512, 2048)
SPLITS = {
    "train": ((8, 16, 32, 64), range(1, 32, 2), 16),
    "validation": ((8, 16, 32, 64), (3, 17, 35, 57), 32),
    "test": ((12, 24, 48), (5, 15, 29, 47, 55, 75, 91, 109), 64),
}


def workloads(split):
    buses, numerators, denom = SPLITS[split]
    for bus, store, num in product(buses, STORES, numerators):
        yield (bus, store, num, denom)


def machine(bus, store):
    if store not in STORES:
        raise ValueError("store")
    h = Machine("decoded" if store else "packed", bus, store=store or 128, rows=8)
    if storage(h)["total"] + 4096 > h.capacity:
        raise ValueError("storage")
    return h


@lru_cache(None)
def segments(h, ages):
    """Nine drained groups of four layers followed by a separate head."""
    out = []
    acc = Counter()
    for i, (_, end, private, shapes) in enumerate(layers(), 1):
        mat = matrix_ops(h, len(ages), shapes)
        acc.update(mat)
        acc["matrix_operand_reads"] += 8 * mat["macs"]
        for p in ages:
            acc.update(private_ops(h, p, private[p]))
        if i % 4 == 0 or end == END:
            acc["cycles"] = acc["matrix"] + acc["private"]
            acc["external"] = acc["model"] + acc["kv_read"] + acc["kv_write"]
            out.append((end, acc))
            acc = Counter()
    total = Counter()
    for _, r in out:
        total.update(r)
    if total != account(h, ages) or len(out) != 10:
        raise ValueError("segment accounting")
    return tuple(out)


@lru_cache(None)
def fragment(h, ages, i, j):
    items = segments(h, ages)
    a = items[i - 1][0] if i else 0
    b = items[j - 1][0]
    acc = Counter()
    for _, r in items[i:j]:
        acc.update(r)
    return a, b, acc


def run(case, action, paid=False, trace=False, attention=None):
    bus, store, num, denom = case
    if action not in (*ACTIONS, "base", "isolated"):
        raise ValueError("action")
    if min(num, denom) <= 0 or (paid and action not in ACTIONS):
        raise ValueError("decision")
    h = machine(bus, store)
    first = (
        account(h, (0,))["cycles"] if attention is None else attention.central_first(h)
    )
    arrival = (first + dispatch(1)) * num // denom
    slice_work = fragment if attention is None else attention.fragment
    now = 0
    ready = [arrival, 0, 0, 0]
    done = [[] for _ in ready]
    counters = Counter()
    usage = Counter()
    state = None
    log = []

    def duration(ages):
        return slice_work(h, ages, 0, 10)[2]["cycles"] + len(ages) * scan(h)

    def emit(kind, cost, lanes, **fields):
        nonlocal now
        if cost <= 0:
            raise ValueError("free event")
        if trace:
            log.append(dict(start=now, cycles=cost, kind=kind, lanes=lanes, **fields))
        counters[kind] += cost
        now += cost

    def issue(group, checks):
        emit("dispatch", dispatch(len(group), checks), group)

    def compute(group, i, j):
        ages = tuple(len(done[lane]) for lane in group)
        a, b, acc = slice_work(h, ages, i, j)
        usage.update(acc)
        emit("execution", acc["cycles"], group, pc=[a, b], ages=list(ages))

    def complete(group):
        emit("scan", scan(h) * len(group), group)
        for lane in group:
            ready[lane] = now
            done[lane].append(now)

    while sum(map(len, done)) < 12:
        pos = [len(x) for x in done]
        queue = sorted(
            (i for i in range(4) if ready[i] <= now and pos[i] < 3),
            key=lambda i: (i != 0, ready[i], i),
        )
        if not queue:
            raise ValueError("idle gap")
        if action == "isolated":
            n, checks = 1, 0
        else:
            n, checks, _ = select("guard", queue, pos, duration, 2)
        group = queue[:n]
        issue(group, checks)
        if 0 in group or action in ("base", "isolated"):
            compute(group, 0, 10)
        else:
            for j in range(1, 10):
                compute(group, j - 1, j)
                emit("poll", 32, group)
                if state is not None or done[0] or now < arrival:
                    continue
                if len({pos[i] for i in group}) != 1 or len(group) != 3:
                    raise ValueError("unexpected background")
                state = (bus, store, pos[group[0]], j)
                if paid:
                    emit("lookup", 16, group)
                if action == "F":
                    continue
                switch = 4096 + ceil(64 * len(group), 128)
                emit("save", switch, group)
                if action == "J":
                    issue([0], 1)
                    compute([0], 0, j)
                    emit("restore", switch, group)
                    group = [0, *group]
                    emit("bind", 64 + 16 * len(group), group)
                    compute(group, j, 10)
                    break
                for _ in range(3 if action == "S" else 1):
                    issue([0], 1)
                    compute([0], 0, 10)
                    complete([0])
                emit("restore", switch, group)
            else:
                compute(group, 9, 10)
        complete(group)
    extra = 0 if attention is None else 432 * attention.history * 8192
    if (
        usage["macs"] != 48274341888 + extra
        or usage["ops"] != 8364
        or usage["kv_read"] + usage["kv_write"] != 10616832 + extra
    ):
        raise ValueError("work mismatch")
    a, b, c = done[0]
    metrics = dict(
        intervals=[a - arrival, b - a, c - b],
        end=now,
        model=usage["model"],
        local=usage["local"],
        decoded=usage["decoded_bytes"],
        response=sum(row[-1] for row in done) - arrival,
        control=now - counters["execution"] - counters["scan"],
        state=list(state) if state else None,
    )
    if trace:
        metrics.update(
            log=log,
            done=done,
            usage=dict(usage),
            arrival=arrival,
            cycles=dict(counters),
        )
    return metrics
