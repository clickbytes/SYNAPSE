"""Manifest checks only; these tests do not launch a benchmark."""

import json
import unittest
from pathlib import Path

from benchmarks.run_frozen_matrix import validate_manifest


ROOT = Path(__file__).resolve().parents[1]


def valid_manifest():
    commands = []
    for backend in ("cpu", "cuda"):
        offload = "0" if backend == "cpu" else "999"
        commands.extend([
            {
                "id": "%s-warmup" % backend,
                "cell": "p128-n64",
                "backend": backend,
                "phase": "warmup",
                "argv": ["-m", "{model}", "-ngl", offload, "-r", "1"],
            },
            {
                "id": "%s-measurement" % backend,
                "cell": "p128-n64",
                "backend": backend,
                "phase": "measurement",
                "argv": ["-m", "{model}", "-ngl", offload, "-r", "10"],
            },
        ])
    return {
        "schema": "synapse-experiment/0.1",
        "status": "preregistered",
        "iteration_id": "I-0001",
        "question_id": "Q-0001",
        "workload": {"model_sha256": "a" * 64},
        "reference": {
            "llama_cpp_revision": "0123456789abcdef",
            "llama_bench_sha256": "b" * 64,
        },
        "protocol": {
            "warmup": 1,
            "repetitions": 10,
            "quality_gate": "same model and quantization",
            "measurement_boundary": "llama-bench process wall time",
            "stop_criteria": "stop at the frozen run budget",
        },
        "budget": {"max_minutes": 30},
        "commands": commands,
    }


class TestBenchmarkRunnerManifest(unittest.TestCase):
    def test_complete_preregistration_is_accepted(self):
        manifest = valid_manifest()
        self.assertIs(validate_manifest(manifest), manifest)

    def test_example_fixture_is_rejected(self):
        path = ROOT / "experiments" / "configurations" / "llama-baseline.example.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "preregistered"):
            validate_manifest(manifest)

    def test_both_backends_and_model_placeholder_are_required(self):
        manifest = valid_manifest()
        manifest["commands"] = [item for item in manifest["commands"] if item["backend"] == "cpu"]
        with self.assertRaisesRegex(ValueError, "both cpu and cuda"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["commands"][0]["argv"] = ["-m", "model.gguf"]
        with self.assertRaisesRegex(ValueError, "placeholder"):
            validate_manifest(manifest)

        manifest = valid_manifest()
        manifest["commands"][1]["argv"][-1] = "9"
        with self.assertRaisesRegex(ValueError, "declared warmup or measurement count"):
            validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
