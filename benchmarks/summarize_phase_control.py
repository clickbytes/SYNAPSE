"""Summarize Q-0015 unprofiled process blocks under the frozen rule."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


MODES = ("compute", "memory", "serial_cm", "serial_mc", "dependency_cm", "dependency_mc",
         "common_cm", "common_mc")
FIXED = ("device_ordinal", "pci", "sm", "runtime_version", "driver_version", "compute_blocks",
         "compute_threads", "rounds", "memory_blocks", "memory_threads", "memory_words")


def load_block(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    if len(rows) != len(MODES) * 7:
        raise ValueError(f"{path}: wrong row count")
    for row in rows:
        mode = row["mode"]
        if (row["schema"] != "synapse-phase-control/0.1" or row["correct"] is not True
                or row["trace_only"] is not False or mode not in MODES):
            raise ValueError(f"{path}: invalid timing row")
        for field in ("host_ns", "device_envelope_ms"):
            value = row[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: invalid {field}")
        envelope = row["device_envelope_ms"]
        for role, inactive in (("compute", mode == "memory"), ("memory", mode == "compute")):
            completion = row[f"{role}_completion_ms"]
            checksum = row[f"{role}_checksum"]
            if inactive:
                if completion is not None or checksum is not None:
                    raise ValueError(f"{path}: inactive {role} has measurements")
            elif (type(completion) not in (int, float) or not math.isfinite(completion)
                  or not 0 < completion <= envelope + 0.001 or checksum is None):
                raise ValueError(f"{path}: invalid {role} completion or checksum")
    return rows


def summarize(paths):
    rows_by_block = [load_block(path) for path in paths]
    fixed = {tuple(row[field] for field in FIXED) for block in rows_by_block for row in block}
    if len(fixed) != 1:
        raise ValueError("fixed work or environment identities differ")
    for role in ("compute", "memory"):
        checksums = {row[f"{role}_checksum"] for block in rows_by_block for row in block
                     if row[f"{role}_checksum"] is not None}
        if len(checksums) != 1:
            raise ValueError(f"{role} outputs differ")

    captured = []
    for block in rows_by_block:
        measured = {(row["iteration"], row["mode"]): row for row in block if row["warmup"] is False}
        iterations = sorted({key[0] for key in measured})
        if len(iterations) != 5 or set(measured) != {(n, mode) for n in iterations for mode in MODES}:
            raise ValueError("missing or duplicate measured round/mode")
        if sum(row["warmup"] is True for row in block) != 2 * len(MODES):
            raise ValueError("wrong warmup count")
        captured.append([[measured[(n, mode)] for mode in MODES] for n in iterations])

    report = {}
    for suffix in ("cm", "mc"):
        serial_medians, ratios, dep_ratios, host_ratios = [], [], [], []
        for block in captured:
            by_round = [{row["mode"]: row for row in group} for group in block]
            serial, common, dependency = (f"{name}_{suffix}" for name in ("serial", "common", "dependency"))
            device = "device_envelope_ms"
            serial_medians.append(median(group[serial][device] for group in by_round))
            ratios.append(median(group[common][device] / group[serial][device] for group in by_round))
            dep_ratios.append(median(group[dependency][device] / group[serial][device] for group in by_round))
            host_ratios.append(median(group[common]["host_ns"] / group[serial]["host_ns"] for group in by_round))
        spread = (max(serial_medians) - min(serial_medians)) / median(serial_medians)
        report[suffix] = {
            "serial_block_medians_ms": serial_medians,
            "serial_relative_span": spread,
            "common_device_ratios_by_block": ratios,
            "common_device_median_ratio": median(ratios),
            "dependency_device_ratios_by_block": dep_ratios,
            "common_host_ratios_by_block": host_ratios,
            "meets_device_threshold": median(ratios) <= 0.95,
        }
    flags = {part["meets_device_threshold"] for part in report.values()}
    resolved = len(flags) == 1 and all(part["serial_relative_span"] <= 0.05 for part in report.values())
    return {
        "status": "resolved_timing" if resolved else "inconclusive_timing",
        "scope": "unprofiled paired envelopes only; separate trace review required",
        "orders": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", type=Path, nargs=4)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.blocks), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(json.dumps({"status": "invalid", "reason": str(error)}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
