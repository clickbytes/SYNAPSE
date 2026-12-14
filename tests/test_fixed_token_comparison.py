"""Synthetic comparison cases; no model is loaded."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.compare_fixed_token_outputs import compare_outputs
from tests.test_benchmark_runner import valid_manifest


def artifact(backend, values):
    return {
        "schema": "m01-fixed-token-output/draft",
        "manifest_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "model_sha256": "c" * 64,
        "executable_sha256": "d" * 64,
        "backend": backend,
        "configuration_id": "pair",
        "invocation_id": backend + "-1",
        "raw_output_sha256": ("e" if backend == "cpu" else "f") * 64,
        "quantity": "synthetic logits",
        "dtype": "float64",
        "axes": ["position", "component"],
        "positions": ["0"],
        "components": ["0", "1"],
        "values": [values],
    }


class TestFixedTokenComparison(unittest.TestCase):
    def test_cli_binds_tolerance_to_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            spec = valid_manifest()
            spec["protocol"]["fixed_token_tolerances"] = {"atol": 0, "rtol": 0}
            spec["workload"]["model_sha256"] = "c" * 64
            spec["protocol"]["fixed_token_executable_sha256"] = "d" * 64
            spec["protocol"]["fixed_token_input_sha256"] = "b" * 64
            manifest.write_bytes(json.dumps(spec).encode())
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            paths = [root / "cpu.json", root / "cuda.json"]
            for path, backend, values in zip(paths, ("cpu", "cuda"), ([0, 0], [1, 0])):
                path.write_text(json.dumps(artifact(backend, values) | {"manifest_sha256": digest}))
            command = [sys.executable, "-m", "benchmarks.compare_fixed_token_outputs",
                       *(str(path) for path in paths), "--manifest", str(manifest)]
            self.assertEqual(subprocess.run(command, capture_output=True, timeout=10).returncode, 1)
            self.assertEqual(subprocess.run(command + ["--atol", "9", "--rtol", "0"],
                                            capture_output=True, timeout=10).returncode, 2)
            manifest.write_bytes(manifest.read_bytes().replace(b'"atol": 0', b'"atol": 9'))
            self.assertEqual(subprocess.run(command, capture_output=True, timeout=10).returncode, 2)
            spec["workload"]["model_sha256"] = "e" * 64
            manifest.write_bytes(json.dumps(spec).encode())
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            for path, backend in zip(paths, ("cpu", "cuda")):
                path.write_text(json.dumps(artifact(backend, [0, 0]) | {"manifest_sha256": digest}))
            result = subprocess.run(command, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn("model_sha256 must match", json.loads(result.stdout)["errors"][0])

    def test_cli_returns_strict_json_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cpu, cuda = root / "cpu.json", root / "cuda.json"
            cpu.write_text(json.dumps(artifact("cpu", [10, 0])), encoding="utf-8")
            cuda.write_text(json.dumps(artifact("cuda", [10, 0.125])), encoding="utf-8")
            before = (cpu.read_bytes(), cuda.read_bytes())
            command = [sys.executable, "-m", "benchmarks.compare_fixed_token_outputs",
                       str(cpu), str(cuda), "--rtol", "0", "--atol"]
            for atol, code, status in (("0.125", 0, "pass"), ("0", 1, "fail"),
                                       ("nan", 2, "inconclusive")):
                with self.subTest(atol=atol):
                    result = subprocess.run(command + [atol], capture_output=True, text=True,
                                            cwd=Path(__file__).resolve().parents[1], timeout=10)
                    self.assertEqual(result.returncode, code, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["status"], status)
                    self.assertEqual(before, (cpu.read_bytes(), cuda.read_bytes()))

    def test_cpu_anchored_tolerance_and_zero_reference(self):
        cpu = artifact("cpu", [10, 0])
        self.assertEqual(compare_outputs(cpu, artifact("cuda", [9, 0.125]),
                                         atol=0.125, rtol=0.1)["status"], "pass")
        self.assertEqual(compare_outputs(cpu, artifact("cuda", [11.2, 0]),
                                         atol=0, rtol=0.1)["status"], "fail")
        self.assertEqual(compare_outputs(cpu, artifact("cuda", [10, 0.25]),
                                         atol=0.125, rtol=0.1)["status"], "fail")

    def test_required_coverage_and_identity(self):
        cpu = artifact("cpu", [10, 0])
        for mutation in ({"values": [[10]]}, {"values": [[10, float("nan")]]},
                         {"input_sha256": "e" * 64}, {"components": ["1", "0"]},
                         {"invocation_id": "cpu-1"}):
            with self.subTest(mutation=mutation):
                cuda = artifact("cuda", [10, 0]) | mutation
                self.assertEqual(compare_outputs(cpu, cuda, atol=0, rtol=0)["status"],
                                 "inconclusive")

    def test_invalid_tolerance_report_remains_serializable(self):
        report = compare_outputs(artifact("cpu", [0, 0]), artifact("cuda", [0, 0]),
                                 atol=float("nan"), rtol=0)
        self.assertEqual(report["status"], "inconclusive")
        json.dumps(report, allow_nan=False)
