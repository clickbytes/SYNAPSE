import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.verify_memory_trial import verify_memory_trial
from tests.test_analyze_memory_trial import example_trial


class TestVerifyMemoryTrial(unittest.TestCase):
    def test_exact_manifest_binding_and_workload_identity(self):
        trial = example_trial()
        trial["provenance"] = {"kernel": "synthetic read", "device": "synthetic CPU",
                               "footprint": "synthetic bytes", "placement": "unverified"}
        entry = {key: value for key, value in trial.items()
                 if key not in {"schema", "manifest_sha256", "process_status", "samples"}}
        raw = json.dumps({"schema": "synapse-memory-manifest/0.1",
                          "configurations": [entry]}).encode()
        trial["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_path, trial_path = root / "manifest.json", root / "trial.json"
            manifest_path.write_bytes(raw)
            trial_path.write_text(json.dumps(trial), encoding="utf-8")
            valid = verify_memory_trial(manifest_path, trial_path)
            self.assertEqual(valid["scientific_acceptance"], "unverified")
            trial["read_bytes"] += 1
            trial_path.write_text(json.dumps(trial), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_memory_trial(manifest_path, trial_path)
            trial["read_bytes"] -= 1
            trial_path.write_text(json.dumps(trial), encoding="utf-8")
            manifest_path.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                verify_memory_trial(manifest_path, trial_path)
