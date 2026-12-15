"""Apply the Q-0024 host-proxy and device-parity criteria to retained blocks."""

import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.summarize_phase_copy import summarize


def run(root):
    modes = ("default", "blocking")
    sizes = (4, 64)
    results = {}
    for mode in modes:
        blocks = []
        for sweep in range(2):
            paths = [root / f"sweep-{sweep}-block-{block}-{mode}.out" for block in range(4)]
            for path in paths:
                if json.loads(path.with_suffix(".json").read_text())["returncode"] != 0:
                    raise ValueError(f"{path}: unsuccessful process")
                if any(json.loads(line)["wait_mode"] != mode for line in path.read_text().splitlines()):
                    raise ValueError(f"{path}: wait policy does not match the capture cell")
            blocks.extend(summarize(paths)["blocks"])
        by_size = {}
        for size in sizes:
            data = [block["sizes_mib"][size] for block in blocks]
            intervals = [(r["host_median_us"], r["device_median_us"]) for r in data]
            all_device_positive = all(d > 0 for _, d in intervals)
            ratio = median(h / d for h, d in intervals) if all_device_positive else None
            bad = sum(h <= 0 for h, _ in intervals)
            by_size[size] = {
                "host_device_block_medians_us": intervals,
                "device_cohort_median_us": median(d for _, d in intervals),
                "median_host_device_ratio": ratio,
                "nonpositive_host_blocks": bad,
                "all_device_positive": all_device_positive,
                "host_proxy_eligible": ratio is not None and 0.5 <= ratio <= 2 and bad == 0,
            }
        results[mode] = by_size
    parity = {
        s: results["blocking"][s]["device_cohort_median_us"] / results["default"][s]["device_cohort_median_us"]
        for s in sizes
    }
    return {"modes": results, "blocking_default_device_ratio": parity,
            "device_parity": all(0.9 <= ratio <= 1.1 for ratio in parity.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.directory), indent=2))
