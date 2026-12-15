"""Post-selection diagnostic only. No ranking changes."""

import json
from simulations.reference import BASE
from simulations.search import predict
from benchmarks.paired import dump


def threshold(ok, low, high):
    if not ok(high):
        return None
    for _ in range(45):
        mid = (low + high) / 2
        if ok(mid):
            high = mid
        else:
            low = mid
    return high


def main():
    data = json.loads((BASE / "summary.json").read_text())
    g = json.loads((BASE / "search/best.json").read_text())
    result = []
    for r in data["rows"]:
        if r["split"] != "test" or r["backend"] != "gpu":
            continue
        n = r["context"]
        for index, phase in enumerate(("pp", "tg")):
            goal = r[phase + "_ms"]

            def ms(**kw):
                return predict(g, n, **kw)[index]

            cases = {
                "nominal": {},
                "tensor_layout": {"measured_layout": True},
                "double_hops": {"routing": 2},
                "double_unpack": {"unpack": 2},
                "half_compute": {"compute_factor": 0.5},
                "one_more_memory_wait": {"stall_ns": 80},
                "half_channels": {"bandwidth": 256},
                "combined": {
                    "routing": 2,
                    "unpack": 2,
                    "stall_ns": 80,
                    "measured_layout": True,
                    "compute_factor": 0.5,
                    "bandwidth": 256,
                },
            }
            result.append(
                dict(
                    context=n,
                    phase=phase,
                    gpu_ms=goal,
                    speculative_ms={k: ms(**v) for k, v in cases.items()},
                    min_bandwidth=threshold(lambda x: ms(bandwidth=x) <= goal, 1, 512),
                    min_compute_fraction=threshold(
                        lambda x: ms(compute_factor=x) <= goal, 0.001, 1
                    ),
                    min_uniform_factor=threshold(
                        lambda x: ms(factor=x) <= goal, 0.001, 1.15
                    ),
                )
            )
    dump(BASE / "stress.json", result)


if __name__ == "__main__":
    main()
