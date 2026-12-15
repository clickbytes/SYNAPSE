"""Score preregistered no-worker GPU counter windows and the preceding gate."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.summarize_phase_energy import energy_sample, interval


def analyze(path, index):
    inv = json.loads(path.read_text(encoding="utf-8-sig"))
    later_seconds = 6 if index % 2 else 15
    if (inv["schema"] != "synapse-nvml-no-worker-pair/0.1" or inv["status"] != "captured"
            or inv["pair"] != index or inv["preceding_seconds"] != 6 or inv["later_seconds"] != later_seconds
            or inv["pci"] != "00000000:01:00.0" or not inv["driver"] or inv["driver"] != inv["driver_after"]):
        raise ValueError("capture, device or requested interval mismatch")
    samples = inv["samples"]
    values = [energy_sample(s)["value"] for s in samples]
    if any(b < a for a, b in zip(values, values[1:])):
        raise ValueError("counter decreased within the paired observation")

    def kept(name, lo, hi):
        start = inv[name + "_start_ns"]
        return [s for s in samples if s["phase"] == name
                and energy_sample(s)["start_ns"] >= start + lo * 1_000_000_000
                and energy_sample(s)["end_ns"] <= start + hi * 1_000_000_000]

    earlier = kept("preceding", 2, 6)
    base = interval(earlier)
    late = interval(kept("later", 1, later_seconds - 1))
    powers = [s["power_mw"] for s in earlier]
    util = [s["utilization_percent"] for s in earlier]
    power_span = gpu_median = gate = None
    if all(p["status"] == 0 for p in powers) and all(u["status"] == 0 for u in util):
        power_span = (max(p["value"] for p in powers) - min(p["value"] for p in powers)) / 1000
        gpu_median = median(u["gpu"] for u in util)
        gate = gpu_median <= 15 and power_span <= 20 and base["counter_rate_w"] < 100
    delta = late["counter_rate_w"] - base["counter_rate_w"]
    return {
        "pair": index, "later_seconds": later_seconds, "status": "eligible_under_continuity_assumption",
        "preceding": base, "placebo": late, "delta_w": delta, "above_10_w": delta > 10,
        "preceding_gpu_median_percent": gpu_median, "preceding_power_span_w": power_span, "quiet_gate": gate,
    }


def summarize(root):
    pairs = []
    for index in range(1, 13):
        try:
            row = analyze(root / f"pair-{index:02d}.json", index)
        except (OSError, ValueError, KeyError, TypeError) as error:
            row = {"pair": index, "status": "missing_or_ineligible", "reason": str(error)}
        pairs.append(row)
    eligible = [r for r in pairs if "quiet_gate" in r]
    groups = {}
    for value, name in ((True, "admitted"), (False, "excluded"), (None, "gate_missing")):
        subset = [r for r in eligible if r["quiet_gate"] is value]
        groups[name] = {"pairs": len(subset), "above_10_w": sum(r["above_10_w"] for r in subset)}
    return {"pairs": pairs, "eligible": len(eligible), "above_10_w": sum(r["above_10_w"] for r in eligible),
            "gate_groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
