"""P1 request replay with concurrent input-vector delivery and projection DMA."""

from itertools import product
import json
from simulations.request_enable import (
    load,
    Hardware,
    simulate,
    replay,
    ROOT,
    cycles,
    network,
)


class Delivery:
    def __init__(self, r, path, beats):
        if r not in (4, 8) or path not in (64, 128, 256, 512) or beats % r:
            raise ValueError("geometry")
        self.r = r
        self.duration = 512 // path
        self.groups = beats // r
        self.slots = [None, None]
        self.loaded = 0
        self.bus_free = 0
        self.log = []

    def tick(self, t, issued):
        group = issued // self.r
        if self.loaded < self.groups and self.loaded - group < 2 and t >= self.bus_free:
            self.bus_free = t + self.duration
            self.slots[self.loaded % 2] = (self.loaded, self.bus_free)
            self.log.append((t, self.bus_free))
            self.loaded += 1
        if group == self.groups:
            return False
        if group >= self.loaded:
            return False
        tag, ready = self.slots[group % 2]
        if tag != group:
            raise ArithmeticError("activation overwrite")
        return t >= ready


def frontier(rows):
    def metrics(x):
        return [*x["total"], x["storage"], x["path"]]

    for x in rows:
        a = metrics(x)
        x["pareto"] = not any(
            y["bus"] == x["bus"]
            and metrics(y) != a
            and all(u <= v for u, v in zip(metrics(y), a))
            for y in rows
        )


def run():
    stream, events, _ = load()
    h = Hardware()
    baseline = simulate(stream, h)
    prior = json.loads((ROOT / "request-enable.json").read_text())
    receipts = [
        json.loads(line)
        for line in (ROOT / "rotation-tokens.jsonl").read_text().splitlines()
    ]
    traffic = {row["rotation"]: row for row in receipts}
    external = [
        sum(t[k] for k in ("weights", "kv_write", "kv_read"))
        for t in baseline["tokens"]
    ]
    if external != prior["external"]:
        raise ArithmeticError("traffic")
    rows = []
    for style in (0, 1):
        table = network(style)[1]
        for r, path in product((4, 8), (64, 128, 256, 512)):
            storage = prior["storage"] + 420 * (r - 4)
            if storage > h.capacity:
                raise ValueError("capacity")
            copies = [
                (t["macs"] - 2 * 4096 * 36 * (i + 1)) * 4 // r
                for i, t in enumerate(baseline["tokens"])
            ]
            if (
                copies != traffic[r]["bytes_per_token"]
                or sum(copies) != traffic[r]["activation_bytes"]
            ):
                raise ArithmeticError("C++ transfer mismatch")
            services = []
            for stalled in (False, True):
                service = {}
                for w in (2560, 4096, 9728):
                    delivery = Delivery(r, path, w // 8)
                    service[w] = cycles(
                        r, table, stalled, 0, 0, 0, beats=w // 8, activation=delivery
                    )
                    if delivery.loaded != delivery.groups:
                        raise ArithmeticError("coverage")
                services.append(service)
            for bus in (32, 64, 128):
                pair = [replay(stream, events, baseline, bus, s) for s in services]
                if r == 4 and path == 512:
                    ref = [x["cycles"][style] for x in prior["rows"] if x["bus"] == bus]
                    if pair != ref:
                        raise ArithmeticError("baseline")
                rows.append(
                    dict(
                        bus=bus,
                        path=path,
                        r=r,
                        policy=("occupied", "elastic")[style],
                        storage=storage,
                        activation_bytes=sum(copies),
                        total=list(map(sum, pair)),
                        decode=[p[-1] for p in pair],
                    )
                )
    frontier(rows)
    return dict(external=sum(external), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
