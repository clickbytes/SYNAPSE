import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.normalize_cpu_memory_capture import normalize_cpu_capture


class TestNormalizeCpuMemoryCapture(unittest.TestCase):
    def test_synthetic_checksum_and_process_status(self):
        config = {
            "configuration_id": "cpu-read", "invocation_id": "probe-1",
            "operation": "streaming", "boundary": "one read pass",
            "read_bytes": 24, "write_bytes": 0, "expected_samples": 1,
            "provenance": {"kernel": "example", "device": "synthetic",
                           "footprint": "24 bytes", "placement": "unverified"},
        }
        checksum = str(sum(i ^ 0x9E3779B97F4A7C15 for i in range(3)) % (1 << 64))
        capture = {
            "schema": "synapse-memory-cpu-raw/draft", "elements": 3,
            "process_status": "complete",
            "declared_read_bytes_per_sample": 24, "requested_samples": 1,
            "expected_checksum": checksum, "scientific_acceptance": "unverified",
            "samples": [{"index": 1, "elapsed_seconds": 1,
                         "checksum": checksum, "checksum_matches": True}],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest, raw_path = root / "manifest.json", root / "raw.json"
            manifest.write_text(json.dumps({"schema": "synapse-memory-manifest/0.1",
                                            "configurations": [config]}))
            raw_path.write_text(json.dumps(capture))
            for returncode, status in ((0, "complete"), (1, "incomplete")):
                report = normalize_cpu_capture(manifest, raw_path, "cpu-read", "probe-1",
                                               returncode=returncode)
                self.assertEqual(analyze_memory_trial(report)["status"], status)
            capture["samples"][0]["checksum"] = str((int(checksum) + 1) % (1 << 64))
            raw_path.write_text(json.dumps(capture))
            try:
                report = normalize_cpu_capture(manifest, raw_path, "cpu-read", "probe-1",
                                               returncode=0)
            except ValueError:
                return
            analysis = analyze_memory_trial(report)
            self.assertEqual(analysis["status"], "incomplete")
            self.assertEqual(analysis["summary"]["valid_samples"], 0)
