import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial


def example_trial():
    return {
        "schema": "synapse-memory-trial/0.1",
        "configuration_id": "cpu-small",
        "invocation_id": "synthetic-1",
        "manifest_sha256": "a" * 64,
        "boundary": "synthetic timed loop",
        "operation": "streaming",
        "read_bytes": 1_000_000_000,
        "write_bytes": 0,
        "expected_samples": 3,
        "process_status": "partial",
        "samples": [
            {"index": 1, "elapsed_seconds": 0.5, "correctness_status": "pass"},
            {"index": 2, "elapsed_seconds": 0.1, "correctness_status": "fail"},
        ],
    }


class TestAnalyzeMemoryTrial(unittest.TestCase):
    def test_cli_reports_exact_digest_and_rejects_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as path:
            trial = Path(path) / "trial.json"
            raw = json.dumps(example_trial()).encode()
            trial.write_bytes(raw)
            command = [sys.executable, "-m", "benchmarks.analyze_memory_trial", str(trial)]
            result = subprocess.run(command, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout)["input_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(trial.read_bytes(), raw)
            trial.write_bytes(b'{"schema":"one","schema":"two"}')
            result = subprocess.run(command, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)

    def test_bad_order_is_rejected(self):
        trial = example_trial()
        trial["samples"].reverse()
        with self.assertRaises(ValueError):
            analyze_memory_trial(trial)

    def test_report_remains_unverified(self):
        report = analyze_memory_trial(example_trial())
        self.assertEqual(report["scientific_acceptance"], "unverified")
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["summary"]["valid_samples"], 1)
        self.assertEqual(report["summary"]["median"], 2)
        self.assertEqual(report["missing_samples"], 1)
        self.assertEqual(report["first_missing_index"], 3)
        self.assertEqual(report["samples"][1]["status"], "failed")

    def test_large_missing_tail_has_constant_size(self):
        trial = example_trial()
        trial["expected_samples"] = 10 ** 12
        report = analyze_memory_trial(trial)
        self.assertEqual(report["missing_samples"], 10 ** 12 - 2)
        self.assertEqual(len(report["samples"]), 2)

    def test_explicit_missing_row_and_absent_tail_are_counted(self):
        trial = example_trial()
        trial["samples"][0]["correctness_status"] = "missing"
        report = analyze_memory_trial(trial)
        self.assertEqual(report["missing_samples"], 2)
        self.assertEqual(report["first_missing_index"], 1)
