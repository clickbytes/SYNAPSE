"""Describe per-process rates in an eligible CPU pilot review; never pool samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from benchmarks.verify_captured_run import _decode_json


def _positive(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def summarize_cpu_memory_pilot(review):
    if not isinstance(review, dict) or review.get("schema") != "synapse-cpu-memory-pilot-review/0.1":
        raise ValueError("unsupported pilot review")
    result = {"schema": "synapse-cpu-memory-pilot-summary/0.1", "scientific_acceptance": "unverified",
              "manifest_sha256": review.get("manifest_sha256"), "journal_sha256": review.get("journal_sha256"),
              "project_git_commit": review.get("project_git_commit"),
              "identical_stdout": review.get("identical_stdout"),
              "statistic": "median effective read GB/s across all samples within each process",
              "comparisons": [], "same_footprint_ratios": None, "process_samples": None, "reason": None,
              "limitations": ["Descriptive only; no pooled samples, threshold, or scientific acceptance.",
                              "Algorithmic read rates do not establish DRAM traffic or cache residency.",
                              "The supplied review and its local journal are declarations, not proof of execution."]}
    if review.get("paired_comparison_eligible") is not True:
        result["reason"] = "pilot review is not eligible"
        return result
    slots = review.get("slots")
    if (review.get("order_status") != "journal_consistent" or review.get("unmatched_captures") != []
            or not isinstance(slots, list) or len(slots) != 4):
        raise ValueError("inconsistent eligible pilot review")
    rates, sizes, process_samples = [], [], []
    for i, slot in enumerate(slots, 1):
        if (not isinstance(slot, dict) or type(slot.get("slot")) is not int or slot["slot"] != i
                or slot.get("status") != "complete" or slot.get("journal_status") != "returned"
                or type(slot.get("read_bytes_per_sample")) is not int or slot["read_bytes_per_sample"] <= 0
                or type(slot.get("expected_samples")) is not int or slot["expected_samples"] < 1
                or not isinstance(slot.get("captures"), list) or len(slot["captures"]) != 1):
            raise ValueError("invalid eligible slot")
        capture = slot["captures"][0]
        if (not isinstance(capture, dict) or capture.get("classification") != "complete"
                or any(capture.get(key) != slot.get(key) for key in ("configuration_id", "invocation_id"))
                or capture.get("manifest_sha256") != review.get("manifest_sha256")):
            raise ValueError("capture identity mismatch")
        analysis = capture.get("analysis")
        if (not isinstance(analysis, dict) or analysis.get("schema") != "synapse-memory-trial-analysis/0.1"
                or analysis.get("status") != "complete" or analysis.get("process_status") != "complete"
                or analysis.get("operation") != "streaming" or analysis.get("manifest_sha256") != review.get("manifest_sha256")
                or any(analysis.get(key) != slot.get(key) for key in ("configuration_id", "invocation_id", "expected_samples"))):
            raise ValueError("invalid capture analysis")
        samples, summary = analysis.get("samples"), analysis.get("summary")
        count = slot["expected_samples"]
        if (not isinstance(samples, list) or len(samples) != count or analysis.get("observed_samples") != count
                or analysis.get("missing_samples") != 0 or not isinstance(summary, dict)
                or summary.get("units") != "decimal GB/s" or summary.get("valid_samples") != count):
            raise ValueError("invalid sample coverage")
        values = []
        for index, sample in enumerate(samples, 1):
            if (not isinstance(sample, dict) or type(sample.get("index")) is not int or sample["index"] != index
                    or sample.get("status") != "ok" or sample.get("correctness_status") != "pass"
                    or not isinstance(sample.get("result"), dict)):
                raise ValueError("invalid sample")
            sample_result = sample["result"]
            value = sample_result.get("read_gb_per_second")
            if (sample_result.get("status") != "ok" or sample_result.get("units") != "decimal GB/s"
                    or not _positive(value) or sample_result.get("write_gb_per_second") != 0
                    or sample_result.get("combined_gb_per_second") != value):
                raise ValueError("invalid effective read rate")
            values.append(value)
        ordered = sorted(values)
        mid = count // 2
        median = ordered[mid] if count % 2 else ordered[mid - 1] + (ordered[mid] - ordered[mid - 1]) / 2
        if summary.get("median") != median or summary.get("min") != ordered[0] or summary.get("max") != ordered[-1]:
            raise ValueError("summary differs from samples")
        rates.append(median)
        sizes.append(slot["read_bytes_per_sample"])
        process_samples.append({"slot": i, "samples": [
            {"index": index, "read_gb_per_second": value} for index, value in enumerate(values, 1)]})
    if not (sizes[0] == sizes[3] < sizes[1] == sizes[2]):
        raise ValueError("invalid small-large-large-small footprints")
    result["process_samples"] = process_samples
    result["same_footprint_ratios"] = []
    for label, numerator, denominator in (("small", 0, 3), ("large", 1, 2)):
        ratio = rates[numerator] / rates[denominator]
        result["same_footprint_ratios"].append({
            "footprint": label, "numerator_slot": numerator + 1, "denominator_slot": denominator + 1,
            "median_rate_ratio": ratio if _positive(ratio) else None,
        })
    for small, large in ((0, 1), (3, 2)):
        ratio = rates[small] / rates[large]
        if not _positive(ratio):
            result["reason"] = "ratio cannot be represented as a positive finite number"
            result["comparisons"] = []
            return result
        result["comparisons"].append({"small_slot": small + 1, "large_slot": large + 1,
                                      "small_median_gb_per_second": rates[small],
                                      "large_median_gb_per_second": rates[large], "small_over_large": ratio})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", help="offline pilot review JSON")
    args = parser.parse_args(argv)
    try:
        raw = Path(args.review).read_bytes()
        report = summarize_cpu_memory_pilot(_decode_json(raw, "pilot review"))
        report["review_sha256"] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
