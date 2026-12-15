"""Audit Q-0015 empty-versus-copy measurements for the two local D2D sizes."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(paths):
    identity = set()
    report = []
    sizes = (4, 64)
    for block, path in enumerate(paths):
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
        expected = {(r, m, s) for r in range(1, 8) for m in ("copy", "empty") for s in sizes}
        pairs = {}
        for row in raw:
            r, mode, size = row["round"], row["mode"], row["size_mib"]
            key = r, mode, size
            if (key not in expected or key in pairs or row["schema"] != "synapse-phase-copy-control/0.1"
                    or row["block"] != block or row["correct"] is not True or row["trace_only"] is not False
                    or row["warmup"] is not (r <= 2) or row["bytes"] != size * 2**20):
                raise ValueError(f"{path}: invalid or duplicate observation {key}")
            words = row["bytes"] // 4
            checksum = words * (7 if mode == "copy" else 0xa5a5a5a5)
            if mode == "copy":
                checksum += 31 * words * (words - 1) // 2
            if row["checksum"] != str(checksum):
                raise ValueError(f"{path}: independent checksum mismatch")
            for value in (row["device_envelope_ms"], row["host_ns"]):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{path}: invalid timing")
            identity.add(tuple(row[field] for field in ("device_ordinal", "pci", "sm", "runtime_version", "driver_version")))
            pairs[key] = row
        if set(pairs) != expected:
            raise ValueError(f"{path}: incomplete timing block")

        def measured(field, factor, size):
            return [
                (pairs[r, "copy", size][field] - pairs[r, "empty", size][field]) * factor
                for r in range(3, 8)
            ]

        by_size = {}
        for size in sizes:
            device = measured("device_envelope_ms", 1000, size)
            host = measured("host_ns", 0.001, size)
            by_size[size] = {"device_us": device, "host_us": host, "device_median_us": median(device),
                             "host_median_us": median(host)}
        report.append({"block": block, "sizes_mib": by_size})
    if len(identity) != 1:
        raise ValueError("device or CUDA versions differ across blocks")
    return {"scope": "paired unprofiled copy minus matched empty envelope",
            "each_block_increment_positive": all(
                cell["device_median_us"] > 0 and cell["host_median_us"] > 0
                for result in report for cell in result["sizes_mib"].values()
            ),
            "each_block_larger_device_increment": all(
                row["sizes_mib"][64]["device_median_us"] > row["sizes_mib"][4]["device_median_us"] for row in report
            ), "blocks": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", type=Path, nargs=4)
    args = parser.parse_args()
    print(json.dumps(summarize(args.blocks), indent=2))
