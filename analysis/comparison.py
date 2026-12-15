"""Generate the test tables without hand transcription."""

import json
from simulations.reference import BASE, demand
from simulations.search import predict, ANCHOR


def num(x):
    return "N/A" if x is None else f"{x:,.3f}"


def build():
    s = json.loads((BASE / "summary.json").read_text())
    stress = json.loads((BASE / "stress.json").read_text())
    g = json.loads((BASE / "search/best.json").read_text())
    out = [
        "# Evaluation on untouched shapes",
        "",
        "Q-0039 · 15 December 2026 · Qwen3-4B Q4_K_M · one sequence · FP16 KV · 32 fixed steps.",
        "",
        "Observed columns are DERIVED from MEASURED durations. Reference estimates are "
        + s["model_label"]
        + " under the joint validation rule. A1 and all resource-normalized scenarios are SPECULATIVE. Rates use the reciprocal of median phase duration. Observed ITL below is the mean within that median duration. No user-facing TTFT, wall-clock request rate or silicon speedup is implied.",
        "",
    ]

    test = [r for r in s["rows"] if r["split"] == "test" and r["backend"] == "gpu"]
    variants = {d["context"]: d for d in s["designs"]}
    misses = [
        str(r["context"]) + " " + k
        for r in test
        for k in ("pp", "tg")
        if variants[r["context"]]["slow_" + k] <= r[k]
    ]
    out.extend(
        [
            "The original matrix stopped on the 1152-token numerical failure. These S2 test shapes were collected after the A1 and reference freezes.",
            "",
            (
                "Reject robust superiority. The pessimistic A1 rate fails to beat observed GPU at "
                + ", ".join(misses)
                + "."
            )
            if misses
            else "Check complete coverage before claiming a pass.",
            "",
            "PP means prefill and TG means teacher-forced decode. The physical references missed their joint validation target. Nominal speed ratios are exploratory only.",
            "",
        ]
    )

    def line(label, values):
        out.append(
            "| "
            + label
            + " | "
            + " | ".join(x if isinstance(x, str) else num(x) for x in values)
            + " |"
        )

    for d in s["designs"]:
        n = d["context"]
        rows = [r for r in s["rows"] if r["context"] == n and r["split"] == "test"]
        if not rows:
            continue
        by_device = {r["backend"]: r for r in rows}
        c, b = by_device["cpu"], by_device["gpu"]
        out.extend([f"## {n} prompt tokens", ""])
        line(
            "Metric",
            ["CPU observed", "GPU observed", "CPU model", "GPU model", "A1 model"],
        )
        line("---", ["---:"] * 5)
        pp, tg = (
            [c[k], b[k], c[k + "_sim"], b[k + "_sim"], d[k]] for k in ("pp", "tg")
        )
        line("Prefill tok/s", pp)
        line("Decode tok/s", tg)
        line("Adverse prefill tok/s", [None] * 4 + [d["slow_pp"]])
        line("Adverse decode tok/s", [None] * 4 + [d["slow_tg"]])
        line("Prefill ms", [1000 * n / v for v in pp])
        line("Mean decode ms/step", [1000 / v for v in tg])
        line(
            "Sum of median phase times, ms",
            [1000 * n / p + 32000 / t for p, t in zip(pp, tg)],
        )
        line("Decode vs observed GPU", [x / b["tg"] for x in tg])
        line(
            "Peak host working set MiB",
            [c["peak_mib"], b["peak_mib"], None, None, None],
        )
        line("Power W, design envelope only", [None] * 4 + [g["power"]])
        line("Area mm², proxy only", [None] * 4 + [g["area"]])
        line("External GB/s, installed assumption", [None] * 4 + [g["bandwidth"]])
        f, size = demand(n, "tg")
        line("Proxy decode MB/step", [None, None, size / 32e6, size / 32e6, None])
        line("Proxy decode FLOP/B", [None, None, f / size, f / size, None])
        line(
            "Fitted effective GB/s",
            [
                None,
                None,
                *[s["model"][x]["bytes_ms"] / 1e6 for x in ("cpu", "gpu")],
                None,
            ],
        )
        line(
            "Endpoint quality",
            ["Pair passed", "Pair passed", "Timing only", "Timing only", "Assumed"],
        )
        line(
            "Decode tok/s range",
            ["%.2f to %.2f" % (x["tg_lo"], x["tg_hi"]) for x in rows]
            + ["%.2f%% error" % x["tg_ape"] for x in rows]
            + ["%.2f to %.2f" % (d["slow_tg"], d["fast_tg"])],
        )
        for name in (
            "End-user TTFT",
            "Physical bytes/token",
            "Energy/token",
            "Peak device allocation",
        ):
            line(name, [None] * 5)
        out.extend(
            [
                "",
                "The first two ranges span repetitions. Model errors are absolute percentages of observed median time. A1 spans the registered service perturbations.",
                "",
            ]
        )
        line(
            "Stress vs observed GPU",
            [
                "GPU ms",
                "A1 ms",
                "Tensor layout ms",
                "Double routing ms",
                "Combined ms",
                "Min GB/s",
                "Min compute fraction",
            ],
        )
        line("---", ["---:"] * 7)
        for t in stress:
            if t["context"] != n:
                continue
            v = t["speculative_ms"]
            line(
                t["phase"],
                [
                    t["gpu_ms"],
                    v["nominal"],
                    v["tensor_layout"],
                    v["double_hops"],
                    v["combined"],
                    t["min_bandwidth"],
                    t["min_compute_fraction"],
                ],
            )
        out += [
            "",
            "The minimum is the first modeled tie or win while changing one variable. N/A means no tie within 512 GB/s or nominal compute. The combined stress halves installed bandwidth and compute utilization, doubles routing and unpack service, uses tensor sizes and adds one assumed 80 ns wait per operation.",
            "",
        ]
        line(
            "Shared bandwidth scenario",
            ["SIMD pp tok/s", "A1 pp tok/s", "SIMD decode tok/s", "A1 decode tok/s"],
        )
        line("---", ["---:"] * 4)
        for cap in (256, 512):
            a = predict(ANCHOR, n, bandwidth=cap)
            x = predict(g, n, bandwidth=cap)
            line(
                str(cap) + " GB/s",
                [1000 * n / a[0], 1000 * n / x[0], 32000 / a[1], 32000 / x[1]],
            )
        out.append("")
    out += [
        "## Interpretation",
        "",
        "A. The bandwidth cap is a service throttle on two virtual machines. No bandwidth-matched physical CPU or GPU experiment was performed. The SIMD anchor is not the measured CPU.",
        "",
        "B. Power parity is unavailable. The 250 W filter concerns design assumptions. Workstation samples cannot isolate CPU package, GPU board, background activity and memory on equivalent boundaries.",
        "",
        "C. Physical runs share IDs and passed endpoint checks. A1 has a timing model only. Quality parity is unresolved. The model omits host orchestration and explicit per-step logit copies to the host. A1 and the physical references therefore do not yet support an end-to-end equivalence claim.",
        "",
        "Physical traffic needs counters. Model traffic is a proxy. TTFT requires sampling and request instrumentation. Host working set is process-wide. Device telemetry samples include the desktop and cannot establish allocation peaks.",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    (BASE / "comparison.md").write_bytes(build().encode())
