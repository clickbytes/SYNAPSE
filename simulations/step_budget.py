"""P1 modeled decode service and break-even budgets. No clock or area calibration."""

import json
from collections import Counter
from simulations.residency import ROOT, KV, SCRATCH, LIMIT
from simulations.p1_groups import load
from simulations.p1_timing import Hardware, simulate

LAYERS = 36
SPLITS = (
    (128, 0),
    (96, 32),
    (64, 64),
    (32, 96),
    (128, 32),
    (128, 64),
    (128, 96),
    (128, 128),
)


def non_kv(stream, lanes, explicit):
    events = []
    segment = [r for r in stream if r[0] == 1]
    result = simulate(segment, Hardware(mac=lanes), events, explicit=explicit)
    counts = Counter(r[2] for r in events)
    if counts["ATTENTION"] != LAYERS or counts["KV_WRITE"] != LAYERS:
        raise ValueError("incomplete step")
    excluded = sum(r[4] - r[3] for r in events if r[2] in ("ATTENTION", "KV_WRITE"))
    return result["tokens"][0]["cycles"] - excluded


def storage(pipelined, remote):
    # Reuse the one-context static vector allocation, replace old attention staging.
    alloc = json.loads((ROOT / "reuse/timing.json").read_text())[0]["allocation"]
    base = sum(v for k, v in alloc.items() if k not in ("kv", "scores"))
    scratch = SCRATCH + int(pipelined) * 4 * KV
    # Retain central fallback. Remote query and response are separate FP32 vectors.
    extra = scratch + 2 * 4096 * 4 if remote else 0
    if base + scratch + extra > LIMIT:
        raise ValueError("capacity exceeded")
    return dict(central=base + scratch, additional=extra)


def run():
    stream, _, _ = load()
    core = {}
    for lanes in sorted({s[0] for s in SPLITS}):
        core[lanes] = non_kv(stream, lanes, False)
        if core[lanes] != non_kv(stream, lanes, True):
            raise ValueError("tile replay mismatch")
    links = {
        (r["positions"], r["route"]): r
        for r in json.loads((ROOT / "memory-side.json").read_text())
        if not r["real"]
    }
    rows = []
    for r in json.loads((ROOT / "service.json").read_text()):
        if (r["link"], r["backing"]) != (32, 128):
            continue
        n = r["n"]
        central = links[n, "central"]
        remote = links[n, "nearby"]
        if (
            central["backing_read"] != remote["backing_read"]
            or central["backing_write"] != remote["backing_write"]
        ):
            raise ValueError("backing service changed")
        ref = core[128] + LAYERS * r["central"]
        for c, m in SPLITS:
            service = r["central"] if m == 0 else r["nearby"][m // 32 - 1]
            cycles = core[c] + LAYERS * service
            rows.append(
                dict(
                    n=n,
                    pipeline=r["pipeline"],
                    central_lanes=c,
                    remote_lanes=m,
                    non_kv=core[c],
                    kv=LAYERS * service,
                    cycles=cycles,
                    saved=ref - cycles,
                    area_headroom_ratio=(ref - cycles) / cycles,
                    energy_headroom_link_bytes=LAYERS
                    * (central["link"] - remote["link"])
                    if m
                    else 0,
                    storage=storage(r["pipeline"], m),
                )
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
