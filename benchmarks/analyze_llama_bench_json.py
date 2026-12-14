#!/usr/bin/env python3
"""Summarize llama-bench JSON repetitions without making cross-run claims."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


SCHEMA = "synapse-llama-bench-analysis/0.1"
IDENTITY_FIELDS = (
    "build_commit",
    "build_number",
    "cpu_info",
    "gpu_info",
    "backends",
    "model_filename",
    "model_size",
    "model_n_params",
    "n_batch",
    "n_ubatch",
    "n_threads",
    "n_gpu_layers",
    "n_prompt",
    "n_gen",
    "n_depth",
    "type_k",
    "type_v",
    "test_time",
)
RATE_REL_TOL = 1e-5
RATE_ABS_TOL = 1e-7
REVIEWED_STDEV_COMMIT = "9fcc40d3d4c42d8187e567243f840899985929e0"


def reject_nonstandard_constant(value):
    raise ValueError("non-finite JSON constant is not allowed: %s" % value)


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def finite_positive_samples(row, field, row_number, *, allow_zero=False):
    values = row.get(field)
    if not isinstance(values, list) or not values:
        raise ValueError("row %d must contain a non-empty %s array" % (row_number, field))
    for index, value in enumerate(values, start=1):
        if not is_finite_number(value):
            raise ValueError("row %d %s[%d] must be finite numeric data" % (row_number, field, index))
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError("row %d %s[%d] must be positive" % (row_number, field, index))
    return [float(value) for value in values]


def finite_number(row, field, row_number, *, allow_zero=False):
    value = row.get(field)
    if not is_finite_number(value):
        raise ValueError("row %d must contain finite numeric %s" % (row_number, field))
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError("row %d %s must be positive" % (row_number, field))
    return float(value)


def summarize_rows(rows, expected_repetitions, *, registered_revision=None):
    """Return per-row descriptive summaries; repetitions are not independent runs."""
    if not isinstance(expected_repetitions, int) or isinstance(expected_repetitions, bool) or expected_repetitions < 1:
        raise ValueError("expected_repetitions must be a positive integer")
    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench JSON must be a non-empty array of result rows")

    summaries = []
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError("row %d must be an object" % row_number)
        for field in ("build_commit", "model_filename"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError("row %d must contain non-empty %s" % (row_number, field))
        token_counts = []
        for field in ("n_prompt", "n_gen"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("row %d must contain a non-negative integer %s" % (row_number, field))
            token_counts.append(value)
        token_count = sum(token_counts)
        if token_count < 1:
            raise ValueError("row %d must describe at least one benchmark token" % row_number)

        times_ns = finite_positive_samples(row, "samples_ns", row_number)
        rates = finite_positive_samples(row, "samples_ts", row_number)
        if len(times_ns) != len(rates):
            raise ValueError("row %d samples_ns and samples_ts lengths differ" % row_number)
        if len(rates) != expected_repetitions:
            raise ValueError(
                "row %d has %d samples; expected %d" % (row_number, len(rates), expected_repetitions)
            )

        reported_average = finite_number(row, "avg_ts", row_number)
        reported_stddev = finite_number(row, "stddev_ts", row_number, allow_zero=True)
        rates_from_durations = [1e9 * token_count / duration for duration in times_ns]
        rates_match_durations = all(
            math.isclose(observed, derived, rel_tol=RATE_REL_TOL, abs_tol=RATE_ABS_TOL)
            for observed, derived in zip(rates, rates_from_durations)
        )
        sample_mean = statistics.fmean(rates)
        average_matches_samples = math.isclose(
            reported_average, sample_mean, rel_tol=RATE_REL_TOL, abs_tol=RATE_ABS_TOL
        )
        commit = row["build_commit"]
        convention_reviewed = (
            (registered_revision is None and commit == REVIEWED_STDEV_COMMIT)
            or (registered_revision == REVIEWED_STDEV_COMMIT
                and len(commit) >= 7 and registered_revision.startswith(commit))
        )
        sample_stddev = statistics.stdev(rates) if len(rates) > 1 else 0.0
        stddev_matches_samples = None
        if convention_reviewed:
            stddev_matches_samples = math.isclose(
                reported_stddev, sample_stddev, rel_tol=RATE_REL_TOL,
                abs_tol=max(RATE_ABS_TOL, abs(sample_mean) * RATE_REL_TOL))
        qc_warnings = []
        if not rates_match_durations:
            qc_warnings.append("samples_ts do not match samples_ns and n_prompt + n_gen within serialization tolerance")
        if not average_matches_samples:
            qc_warnings.append("reported avg_ts does not match the mean of samples_ts within serialization tolerance")
        if stddev_matches_samples is False:
            qc_warnings.append("reported stddev_ts differs from sample standard deviation under reviewed S-0007 convention")
        identity = {field: row[field] for field in IDENTITY_FIELDS if field in row}
        summaries.append({
            "row_number": row_number,
            "identity": identity,
            "sample_count": len(rates),
            "throughput_tokens_per_second": {
                "reported_average": reported_average,
                "reported_stddev": reported_stddev,
                "sample_mean": sample_mean,
                "sample_median": statistics.median(rates),
                "sample_min": min(rates),
                "sample_max": max(rates),
                "sample_stddev": sample_stddev,
                "sample_population_stddev": statistics.pstdev(rates),
            },
            "quality_checks": {
                "samples_ts_matches_samples_ns": rates_match_durations,
                "reported_average_matches_samples": average_matches_samples,
                "reported_stddev_matches_samples": stddev_matches_samples,
                "stddev_convention_reviewed": convention_reviewed,
                "warnings": qc_warnings,
            },
            "duration_nanoseconds": {
                "sample_mean": statistics.fmean(times_ns),
                "sample_median": statistics.median(times_ns),
                "sample_min": min(times_ns),
                "sample_max": max(times_ns),
            },
        })

    return summaries


def analyze_file(input_path, expected_repetitions):
    input_path = Path(input_path)
    raw_bytes = input_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        rows = json.loads(raw_bytes.decode("utf-8"), parse_constant=reject_nonstandard_constant)
    except UnicodeDecodeError as exc:
        raise ValueError("input must be UTF-8 JSON") from exc
    summaries = summarize_rows(rows, expected_repetitions)
    return {
        "schema": SCHEMA,
        "input_sha256": digest,
        "input_classification": "unverified input; this report does not establish hardware provenance",
        "expected_repetitions_per_row": expected_repetitions,
        "row_count": len(summaries),
        "rows": summaries,
        "interpretation_limits": [
            "Statistics describe repetitions within each llama-bench row only.",
            "No confidence intervals, significance tests, energy values, or cross-row rankings are computed.",
            "The llama-bench backends field is retained as build metadata and does not prove execution placement.",
            "Rate consistency checks follow the source behavior reviewed at mutable master and must be reconfirmed against the pinned build.",
            "Hardware identity, model identity, build identity, and placement require independent run provenance checks.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="raw llama-bench JSON output file")
    parser.add_argument("--repetitions", type=int, required=True, help="registered repetition count")
    parser.add_argument("--output", help="write report JSON here; defaults to stdout")
    args = parser.parse_args(argv)
    try:
        report = analyze_file(args.input, args.repetitions)
        output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            Path(args.output).write_text(output, encoding="utf-8")
        else:
            sys.stdout.write(output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
