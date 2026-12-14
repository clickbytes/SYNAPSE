"""Synthetic parser checks; these fixtures are not hardware measurements."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.analyze_llama_bench_json import REVIEWED_STDEV_COMMIT, analyze_file, summarize_rows


def sample_row():
    return {
        "build_commit": "0123456789abcdef",
        "build_number": 1,
        "type_k": "f16",
        "type_v": "f16",
        "cpu_info": "synthetic CPU",
        "gpu_info": "synthetic GPU",
        "backends": "CUDA",
        "model_filename": "fixture.gguf",
        "model_size": 1024,
        "model_n_params": 100,
        "n_batch": 64,
        "n_ubatch": 32,
        "n_threads": 4,
        "n_gpu_layers": 0,
        "n_prompt": 1,
        "n_gen": 0,
        "n_depth": 0,
        "test_time": "synthetic",
        "avg_ts": 10.0,
        "stddev_ts": 1.0,
        "samples_ns": [111111111, 100000000, 90909091],
        "samples_ts": [9.0, 10.0, 11.0],
    }


class TestLlamaBenchAnalysis(unittest.TestCase):
    def test_reviewed_build_standard_deviation_consistency(self):
        row = sample_row()
        row["build_commit"] = "9fcc40d"
        checks = summarize_rows([row], 3, registered_revision=REVIEWED_STDEV_COMMIT)[0]["quality_checks"]
        self.assertTrue(checks["stddev_convention_reviewed"])
        self.assertTrue(checks["reported_stddev_matches_samples"])

        row["stddev_ts"] = 5.0
        checks = summarize_rows([row], 3, registered_revision=REVIEWED_STDEV_COMMIT)[0]["quality_checks"]
        self.assertFalse(checks["reported_stddev_matches_samples"])
        self.assertTrue(checks["warnings"])

        for revision in (None, "9fcc40d" + "0" * 33):
            with self.subTest(revision=revision):
                checks = summarize_rows([row], 3, registered_revision=revision)[0]["quality_checks"]
                self.assertIsNone(checks["reported_stddev_matches_samples"])
                self.assertFalse(checks["stddev_convention_reviewed"])

        row["build_commit"] = "0123456789abcdef"
        checks = summarize_rows([row], expected_repetitions=3)[0]["quality_checks"]
        self.assertFalse(checks["stddev_convention_reviewed"])
        self.assertIsNone(checks["reported_stddev_matches_samples"])

    def test_summarizes_each_row_descriptively_and_retains_build_metadata(self):
        summary = summarize_rows([sample_row()], expected_repetitions=3)
        self.assertEqual(len(summary), 1)
        row = summary[0]
        self.assertEqual(row["sample_count"], 3)
        self.assertEqual(row["identity"]["backends"], "CUDA")
        self.assertEqual(row["throughput_tokens_per_second"]["sample_mean"], 10.0)
        self.assertEqual(row["throughput_tokens_per_second"]["sample_median"], 10.0)
        self.assertEqual(row["duration_nanoseconds"]["sample_median"], 100000000.0)
        self.assertTrue(row["quality_checks"]["samples_ts_matches_samples_ns"])
        self.assertTrue(row["quality_checks"]["reported_average_matches_samples"])

    def test_flags_inconsistent_redundant_sample_rates(self):
        row = sample_row()
        row["samples_ts"][0] = 9.5
        summary = summarize_rows([row], expected_repetitions=3)[0]
        self.assertFalse(summary["quality_checks"]["samples_ts_matches_samples_ns"])
        self.assertTrue(summary["quality_checks"]["warnings"])

    def test_does_not_merge_duplicate_rows(self):
        rows = [sample_row(), sample_row()]
        summaries = summarize_rows(rows, expected_repetitions=3)
        self.assertEqual([item["row_number"] for item in summaries], [1, 2])

    def test_rejects_repetition_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "expected 4"):
            summarize_rows([sample_row()], expected_repetitions=4)

    def test_rejects_misaligned_sample_arrays(self):
        row = sample_row()
        row["samples_ns"].pop()
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            summarize_rows([row], expected_repetitions=3)

    def test_rejects_nonfinite_and_nonpositive_samples(self):
        for bad_value in (float("nan"), float("inf"), 0.0, -1.0):
            row = sample_row()
            row["samples_ts"][0] = bad_value
            with self.subTest(value=bad_value), self.assertRaises(ValueError):
                summarize_rows([row], expected_repetitions=3)

    def test_file_report_hashes_exact_input_and_marks_provenance_unverified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps([sample_row()]), encoding="utf-8")
            report = analyze_file(path, expected_repetitions=3)
        self.assertEqual(len(report["input_sha256"]), 64)
        self.assertIn("unverified", report["input_classification"])
        self.assertEqual(report["row_count"], 1)


if __name__ == "__main__":
    unittest.main()
