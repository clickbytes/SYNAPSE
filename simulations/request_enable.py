"""P1 serial request timing with C-0110 tile controls and overlapping DMA."""

from functools import cache
import json
from simulations.p1_groups import load
from simulations.p1_timing import Hardware, ceil, simulate
from simulations.enable_cost import cycles, network, ROOT


@cache
def matrix(tiles, dma, service):
    release = [0, 0]
    transfer = end = 0
    for i in range(tiles):
        transfer = max(transfer, release[i % 2]) + dma
        end = max(transfer, end) + service
        release[i % 2] = end
    closed = dma + service + (tiles - 1) * max(service, dma)
    if closed != end:
        raise ArithmeticError("tile overlap")
    return end


def replay(stream, events, baseline, bus, service):
    totals = []
    for row, event in zip(stream, events, strict=True):
        pos, pc, op, d, a, _, weight, n, kv = row
        p, i, name, start, end, payload, cache_bytes, local = event
        if (pos, pc, op, weight, kv) != (p, i, name, payload, cache_bytes):
            raise ValueError("event")
        if pc == 0:
            regs = {}
            totals.append(
                dict(
                    cycles=0,
                    weights=0,
                    kv_read=0,
                    kv_write=0,
                    tiles=0,
                    matvec_macs=0,
                    instructions=0,
                )
            )
        result = totals[pos]
        if pc != result["instructions"]:
            raise ValueError("instruction order")
        elapsed = end - start
        if op == "MATVEC":
            width = regs[a]
            tiles, tail = divmod(n, 16)
            size, residue = divmod(weight, tiles)
            if tail or residue or width % 256:
                raise ValueError("tile")
            dma = 12 + ceil(size, bus)
            elapsed = 1 + ceil(4 * width, 128) + matrix(tiles, dma, service[width] + 1)
            result["tiles"] += tiles
            result["matvec_macs"] += n * width
        if n:
            regs[d] = n
        result["instructions"] += 1
        result["cycles"] += elapsed
        result["weights"] += weight
        result["kv_write" if op == "KV_WRITE" else "kv_read"] += kv
    for pos, (row, ref) in enumerate(zip(totals, baseline["tokens"], strict=True)):
        if (
            row["instructions"] != 697
            or row["matvec_macs"] + 2 * 4096 * 36 * (pos + 1) != ref["macs"]
            or any(
                row[k] != ref[k] for k in ("weights", "kv_write", "kv_read", "tiles")
            )
        ):
            raise ArithmeticError("coverage")
    return [t["cycles"] for t in totals]


def run():
    stream, events, _ = load()
    baseline = simulate(stream, Hardware())
    if len(stream) != 2788:
        raise ValueError("request length")
    # Two four-block banks, forwarding, row totals, activation registers and arithmetic payload.
    storage = baseline["allocated"] + 2 * 4 * 210 + 512 + 64 + 1024 + 1036
    if storage > Hardware().capacity:
        raise ValueError("capacity")
    external = [
        sum(t[k] for k in ("weights", "kv_write", "kv_read"))
        for t in baseline["tokens"]
    ]
    tables = [network(i)[1] for i in (0, 1)]
    prior = json.loads((ROOT / "enable-cost.json").read_text())["rows"]
    rows = []
    for stalled in (False, True):
        services = [
            {
                w: cycles(4, table, stalled, 0, 0, 0, beats=w // 8)
                for w in (2560, 4096, 9728)
            }
            for table in tables
        ]
        if [s[2560] for s in services] != next(
            x["pairs"][0] for x in prior if x["r"] == 4 and x["stalled"] == stalled
        ):
            raise ArithmeticError("tile baseline")
        for bus in (32, 64, 128):
            pair = [replay(stream, events, baseline, bus, s) for s in services]
            totals = [sum(t) for t in pair]
            rows.append(
                dict(
                    stalled=stalled,
                    bus=bus,
                    cycles=pair,
                    prefill=[sum(t[:3]) for t in pair],
                    decode=[t[3] for t in pair],
                    total=totals,
                    margin=1 - totals[1] / totals[0],
                    service=services,
                )
            )
    return dict(storage=storage, external=external, rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
