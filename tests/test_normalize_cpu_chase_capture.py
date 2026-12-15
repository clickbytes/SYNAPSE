import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.analyze_memory_trial import analyze_memory_trial
from benchmarks.memory_chase_oracle import expected_terminal
from benchmarks.normalize_cpu_chase_capture import normalize_cpu_chase_capture


def fixture():
    entry = {"configuration_id": "c", "invocation_id": "i", "operation": "dependent-hop",
             "boundary": "one chain", "nodes": 4, "hops": 5, "expected_samples": 2,
             "max_payload_bytes": 128, "max_total_hops": 10, "seed": "42", "start": "0",
             "cycle_algorithm": "splitmix64-fisher-yates/1",
             "provenance": {"kernel": "k", "device": "d", "footprint": "f", "placement": "p"}}
    raw = {"schema": "synapse-memory-cpu-chase-raw/0.1", "process_status": "complete",
           "scientific_acceptance": "unverified", "nodes": 4, "hops": 5, "requested_samples": 2,
           "max_payload_bytes": 128, "max_total_hops": 10, "seed": "42", "start": "0",
           "cycle_algorithm": "splitmix64-fisher-yates/1", "oracle_coverage": "validated-single-cycle-order",
           "expected_terminal": "3", "samples": [{"index": i, "terminal": "3", "terminal_matches": True,
                                                       "elapsed_seconds": 1e-6} for i in (1, 2)]}
    return entry, raw


class TestNormalizeCpuChaseCapture(unittest.TestCase):
    def test_tiny_cycle_and_complete(self):
        # Fixed 0 -> 3 -> 1 -> 2 -> 0 for four nodes and seed 42.
        self.assertEqual([expected_terminal(4, 42, 0, hops) for hops in range(5)], [0, 3, 1, 2, 0])
        entry, raw = fixture()
        with tempfile.TemporaryDirectory() as folder:
            manifest, capture = Path(folder) / "manifest.json", Path(folder) / "raw.json"
            manifest.write_text(json.dumps({"schema": "synapse-memory-manifest/0.1", "configurations": [entry]}))
            capture.write_text(json.dumps(raw))
            trial = normalize_cpu_chase_capture(manifest, capture, "c", "i", returncode=0)
            result = analyze_memory_trial(trial)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["summary"]["units"], "ns/hop")
            self.assertAlmostEqual(result["summary"]["median"], 200)
            self.assertEqual(normalize_cpu_chase_capture(manifest, capture, "c", "i", returncode=1)["process_status"], "partial")

    def test_tampering_and_partial_failure(self):
        entry, original = fixture()
        with tempfile.TemporaryDirectory() as folder:
            manifest, capture = Path(folder) / "manifest.json", Path(folder) / "raw.json"
            manifest.write_text(json.dumps({"schema": "synapse-memory-manifest/0.1", "configurations": [entry]}))
            def normalize(raw):
                capture.write_text(json.dumps(raw))
                return normalize_cpu_chase_capture(manifest, capture, "c", "i", returncode=1)
            for change in (lambda r: r.update(seed="43"),
                           lambda r: r.update(expected_terminal="2"),
                           lambda r: r["samples"][0].update(terminal="2"),
                           lambda r: r["samples"][0].update(terminal_matches=False),
                           lambda r: r["samples"][0].update(elapsed_seconds=None),
                           lambda r: r.update(seed="042")):
                raw = copy.deepcopy(original)
                change(raw)
                with self.assertRaises(ValueError):
                    normalize(raw)
            partial = copy.deepcopy(original)
            partial["process_status"] = "partial"
            partial["samples"][1].update(terminal="2", terminal_matches=False)
            trial = normalize(partial)
            self.assertEqual(trial["samples"][1]["correctness_status"], "fail")
            self.assertEqual(analyze_memory_trial(trial)["status"], "incomplete")
            partial["samples"][0].update(terminal="2", terminal_matches=False)
            with self.assertRaises(ValueError):
                normalize(partial)
