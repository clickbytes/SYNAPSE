import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.normalize_cpu_memory_capture import normalize_cpu_capture
from benchmarks.verify_memory_trial import verify_memory_trial


class TestNormalizeCpuMemoryCapture(unittest.TestCase):
    def test_position_checks_and_legacy(self):
        pattern = 0x9E3779B97F4A7C15
        config = {"configuration_id": "c", "invocation_id": "i", "operation": "streaming",
                  "boundary": "read", "read_bytes": 24, "write_bytes": 0, "expected_samples": 1,
                  "provenance": {"kernel": "k", "device": "d", "footprint": "f", "placement": "p"}}
        values = [i ^ pattern for i in range(3)]
        checksum = str(sum(values) % (1 << 64))
        swapped = [values[1], values[0], values[2]]
        self.assertEqual(sum(values), sum(swapped))
        capture = {"schema": "synapse-memory-cpu-raw/draft", "elements": 3,
                   "process_status": "complete", "declared_read_bytes_per_sample": 24,
                   "requested_samples": 1, "expected_checksum": checksum,
                   "samples": [{"index": 1, "elapsed_seconds": 1, "checksum": checksum, "checksum_matches": True}]}
        with tempfile.TemporaryDirectory() as folder:
            manifest, raw = Path(folder) / "manifest.json", Path(folder) / "raw.json"
            def normalize():
                manifest.write_text(json.dumps({"schema": "synapse-memory-manifest/0.1", "configurations": [config]}))
                raw.write_text(json.dumps(capture))
                return normalize_cpu_capture(manifest, raw, "c", "i", returncode=0)
            self.assertEqual(normalize()["process_status"], "complete")
            config["position_checks"] = True
            with self.assertRaisesRegex(ValueError, "position checks"):
                normalize()
            capture["position_checks"] = [{"index": i, "value": str(v)} for i, v in enumerate(values)]
            normalized = normalize()
            self.assertEqual(normalized["process_status"], "complete")
            trial = Path(folder) / "trial.json"
            trial.write_text(json.dumps(normalized))
            self.assertEqual(verify_memory_trial(manifest, trial)["status"], "complete")
            del normalized["position_checks"]
            trial.write_text(json.dumps(normalized))
            with self.assertRaisesRegex(ValueError, "required position checks missing"):
                verify_memory_trial(manifest, trial)
            capture["position_checks"][0]["value"] = str(swapped[0])
            with self.assertRaisesRegex(ValueError, "position checks"):
                normalize()
            capture["position_checks"][0]["value"] = str(values[0])
            capture["position_checks"][1]["index"] = 0
            with self.assertRaisesRegex(ValueError, "position checks"):
                normalize()
            config["position_checks"] = "true"
            with self.assertRaisesRegex(ValueError, "boolean"):
                normalize()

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
            config["affinity"] = {"platform": "windows", "group": 0, "cpu": 0}
            manifest.write_text(json.dumps({"schema": "synapse-memory-manifest/0.1",
                                            "configurations": [config]}))
            capture["affinity"] = dict(config["affinity"], verified_before=True, verified_after=True)
            raw_path.write_text(json.dumps(capture))
            report = normalize_cpu_capture(manifest, raw_path, "cpu-read", "probe-1", returncode=0)
            self.assertEqual(report["affinity"], capture["affinity"])
            for field, rejected in (("cpu", True), ("group", 1), ("verified_before", 1), ("verified_after", False)):
                previous = capture["affinity"][field]
                capture["affinity"][field] = rejected
                raw_path.write_text(json.dumps(capture))
                with self.assertRaisesRegex(ValueError, "affinity"):
                    normalize_cpu_capture(manifest, raw_path, "cpu-read", "probe-1", returncode=0)
                capture["affinity"][field] = previous
            capture["affinity"]["verified_after"] = False
            capture["process_status"] = "partial"
            raw_path.write_text(json.dumps(capture))
            report = normalize_cpu_capture(manifest, raw_path, "cpu-read", "probe-1", returncode=1)
            self.assertEqual(report["process_status"], "partial")
            capture["affinity"]["verified_after"] = True
            capture["process_status"] = "complete"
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
