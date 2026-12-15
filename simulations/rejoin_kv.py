"""Evaluate placement with fixed histories, paid packets and a finite staging bank."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import argparse
import json
from simulations.rejoin_core import run, fragment, machine
from simulations.rejoin_study import read, qualify
from simulations.sharing_service import storage, private_ops

HISTORIES = (0, 128, 1024, 4096, 8192)
MODEL = 2497280256
CAPACITY = 8 * 2**30


def reserve(history):
    if type(history) is not int or history < 0:
        raise ValueError("history")
    return MODEL + 4 * 36 * (history + 3) * 8192


@lru_cache(None)
def fast(n, bus, nearby, workers, recurrence, buffers):
    if (
        type(n) is not int
        or not 1 <= n <= 40960
        or bus not in (8, 32, 64)
        or type(nearby) is not bool
        or workers not in (16, 32)
        or recurrence not in (1, 4)
        or buffers not in (1, 2)
    ):
        raise ValueError("unsupported service")
    waves = 32 // workers
    unit = 64 + waves * (128 * recurrence + 2 + 32 + 3 * 128)
    width = 64 if nearby else bus
    full, tail = divmod(n, 4)
    d = 12 + 32768 // width
    c = 4 * unit
    chunks = full + int(tail > 0)
    dma = chunks * 12 + n * 8192 // width
    compute = n * unit
    elapsed = dma + compute
    if buffers == 2 and full:
        # First drain includes both stages. Steady state repeats the slower one.
        period = max(d, c)
        elapsed = d + c + (full - 1) * period
        if tail:
            last_dma = d + (full - 1) * period
            elapsed = max(elapsed, last_dma + 12 + tail * 8192 // width) + tail * unit
    transfer = 2 * (12 + 16384 // bus) if nearby else 0
    return dict(
        cycles=1 + transfer + 256 + elapsed + waves * 1024,
        read_bytes=8192 * n,
        link_bytes=32768 if nearby else 8192 * n,
        chunks=chunks,
        dma_busy=dma,
        compute_busy=compute,
    )


@dataclass(frozen=True)
class Attention:
    history: int
    nearby: bool
    workers: int
    recurrence: int
    buffers: int

    def __post_init__(self):
        if reserve(self.history) > CAPACITY:
            raise ValueError("backing capacity")
        if not self.nearby and self.workers != 32:
            raise ValueError("central provision")
        fast(
            self.history + 3,
            32,
            self.nearby,
            self.workers,
            self.recurrence,
            self.buffers,
        )

    def capacity(self, h):
        total = storage(h)["total"] + 2 * 16384 + 32 * 1040 + self.buffers * 32768
        if total > h.capacity:
            raise ValueError("staging capacity")
        return total

    def central_first(self, h):
        self.capacity(h)
        central = replace(self, nearby=False, workers=32)
        return central.fragment(h, (0,), 0, 10)[2]["cycles"]

    @lru_cache(None)
    def delta(self, h, p):
        old = private_ops(h, p, [("ATTENTION", 0, 4096, 8192 * (p + 1))])
        new = fast(
            self.history + p + 1,
            h.bus,
            self.nearby,
            self.workers,
            self.recurrence,
            self.buffers,
        )
        extra = self.history * 8192
        diff = new["cycles"] - old["private"]
        return dict(
            cycles=diff,
            private=diff,
            local=2 * extra,
            kv_read=extra,
            external=extra,
            kv_link=8192 + new["link_bytes"],
            macs=extra,
            attention=new["cycles"],
            online_positions=self.history + p + 1,
            attn_dma=new["dma_busy"],
            attn_compute=new["compute_busy"],
        )

    @lru_cache(maxsize=16384)
    def fragment(self, h, ages, i, j):
        a, b, source = fragment(h, ages, i, j)
        acc = source.copy()
        count = 4 * (min(9, j) - min(9, i))
        if count:
            for age in ages:
                for k, v in self.delta(h, age).items():
                    acc[k] += count * v
        return a, b, acc


def check_events():
    from simulations.rejoin_kv_check import explicit

    count = 0
    positions = sorted(
        {n + j for n in HISTORIES[:-1] for j in (1, 2, 3)}
        | {4, 5, 7, 8, 9, 16, 31, 255, 1152, 4096, 40960}
    )
    for n, bus, (near, workers), rec, buffers in product(
        positions, (8, 32, 64), ((False, 32), (True, 32), (True, 16)), (1, 4), (1, 2)
    ):
        args = n, bus, near, workers, rec, buffers
        if explicit(*args) != fast(*args):
            raise ValueError(args)
        count += 1
    return count


def record(case, action, engine):
    r = run(case, action, trace=True, attention=engine)
    used = r["usage"]
    pos = 432 * (engine.history + 2)
    if (
        used["online_positions"] != pos
        or used["kv_read"] != 8192 * pos
        or used["kv_write"] != 432 * 8192
        or used["kv_link"]
        != 432 * 8192 + (432 * 32768 if engine.nearby else pos * 8192)
    ):
        raise ValueError("KV totals")
    return dict(
        intervals=r["intervals"],
        end=r["end"],
        arrival=r["arrival"],
        model=r["model"],
        kv_link=used["kv_link"],
        kv_backing=used["kv_read"] + used["kv_write"],
        attention=used["attention"],
        control=r["control"],
        local=r["local"] + 7292928 + (384 if r["state"] else 0),
        decoded=r["decoded"],
        coefficients=used["decode"] * 128,
        macs=used["macs"],
        response=r["response"],
    )


def study():
    checked = check_events()
    rejected = []
    rows = []
    for history in HISTORIES:
        backing = reserve(history)
        if backing > CAPACITY:
            rejected.append(dict(history=history, backing=backing))
            continue
        for bus, store, num, rec, buffers in product(
            (8, 32, 64), (0, 2048), (3, 19), (1, 4), (1, 2)
        ):
            row = dict(
                history=history,
                backing=backing,
                bus=bus,
                store=store,
                num=num,
                recurrence=rec,
                buffers=buffers,
            )
            for mode, workers in (("central", 32), ("near", 32), ("small", 16)):
                engine = Attention(history, mode != "central", workers, rec, buffers)
                row["local_capacity_used"] = engine.capacity(machine(bus, store))
                result = {
                    a: record((bus, store, num, 16), a, engine)
                    for a in ("base", "isolated", "J", "S")
                }
                for a in ("J", "S"):
                    qualify(result[a], result["base"], result["isolated"])
                row[mode] = result
            if (
                len(
                    {
                        r["arrival"]
                        for m in ("central", "near", "small")
                        for r in row[m].values()
                    }
                )
                != 1
            ):
                raise ValueError("arrival drift")
            rows.append(row)
    control = {}
    for b in (1, 2):
        pairs = [
            (r["central"][a]["end"], r["near"][a]["end"])
            for r in rows
            if (r["history"], r["bus"], r["recurrence"], r["buffers"])
            == (4096, 32, 4, b)
            for a in ("J", "S")
        ]
        if len(pairs) != 8:
            raise ValueError("gate matrix")
        control[str(b)] = sum(100 * n <= 95 * c for c, n in pairs)
    return dict(
        checked=checked,
        rejected=rejected,
        at_least_five_percent=control,
        passed=control["2"] == 8,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    d = study()
    if args.check:
        if d != read("kv"):
            raise ValueError("KV drift")
        print(d["checked"], d["at_least_five_percent"], d["passed"])
    else:
        print(json.dumps(d, separators=(",", ":"), allow_nan=False))
