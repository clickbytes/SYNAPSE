import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_benchmark_runner import valid_manifest
from tests.test_fixed_token_comparison import artifact


class TestRegisteredScope(unittest.TestCase):
    def test_paired_raw_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            outputs = [root / "cpu.json", root / "cuda.json"]
            raw_paths = [root / "cpu.raw", root / "cuda.raw"]
            for path, contents in zip(raw_paths, (b"cpu-data", b"cuda-data")):
                path.write_bytes(contents)
            for path, raw, backend in zip(outputs, raw_paths, ("cpu", "cuda")):
                path.write_text(json.dumps(artifact(backend, [0, 0]) |
                                           {"raw_output_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}))
            command = [sys.executable, "-m", "benchmarks.compare_fixed_token_outputs", *(str(p) for p in outputs),
                       "--atol", "0", "--rtol", "0"]
            def invoke(extra):
                result = subprocess.run(command + extra, capture_output=True, text=True, timeout=10)
                return result.returncode, json.loads(result.stdout)
            self.assertEqual(invoke([])[1]["raw_output_verification"]["status"], "declaration_only")
            args = ["--cpu-raw", str(raw_paths[0]), "--cuda-raw", str(raw_paths[1])]
            code, report = invoke(args)
            self.assertEqual((code, report["raw_output_verification"]["status"]), (0, "checked"))
            self.assertEqual(report["raw_output_verification"]["cpu_sha256"], hashlib.sha256(b"cpu-data").hexdigest())
            self.assertEqual(invoke(["--cpu-raw", str(raw_paths[0])])[0], 2)
            self.assertEqual(invoke(["--cpu-raw", str(raw_paths[1]), "--cuda-raw", str(raw_paths[0])])[1]
                             ["raw_output_verification"]["status"], "mismatch")
            raw_paths[0].write_bytes(b"changed")
            code, report = invoke(args)
            self.assertEqual((code, report["status"], report["raw_output_verification"]["status"]),
                             (2, "inconclusive", "mismatch"))
            raw_paths[0].unlink()
            self.assertEqual(invoke(args)[0], 2)

    def test_manifest_scope_and_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = valid_manifest()
            manifest["workload"]["model_sha256"] = "c" * 64
            manifest["protocol"].update(fixed_token_input_sha256="b" * 64,
                fixed_token_executable_sha256="d" * 64, fixed_token_tolerances={"atol": 0, "rtol": 0})
            scope = {"configuration_id": "pair", "quantity": "synthetic logits", "dtype": "float64",
                     "positions": ["0"], "components": ["0", "1"]}
            manifest_path = root / "manifest.json"
            paths = [root / "cpu.json", root / "cuda.json"]

            def invoke(mutation=None, input_file=None):
                data = json.dumps(manifest).encode()
                manifest_path.write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                for path, backend in zip(paths, ("cpu", "cuda")):
                    row = artifact(backend, [0, 0]) | {"manifest_sha256": digest}
                    if mutation:
                        row.update(mutation)
                    path.write_text(json.dumps(row))
                command = [sys.executable, "-m", "benchmarks.compare_fixed_token_outputs",
                           *(str(path) for path in paths), "--manifest", str(manifest_path)]
                if input_file is not None:
                    command.extend(["--input-file", str(input_file)])
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                return result.returncode, json.loads(result.stdout)

            code, report = invoke()
            self.assertEqual((code, report["scope_status"]), (0, "undeclared"))
            self.assertEqual(report["scientific_acceptance"], "unverified")
            self.assertEqual(report["input_verification"]["status"], "declaration_only")
            manifest["protocol"]["fixed_token_scopes"] = [scope, scope | {"configuration_id": "other"}]
            code, report = invoke()
            self.assertEqual((code, report["scope_status"]), (0, "matched"))
            for mutation in ({"quantity": "different"}, {"axes": ["component", "position"]},
                             {"configuration_id": "absent"}, {"positions": [1]}):
                with self.subTest(mutation=mutation):
                    code, report = invoke(mutation)
                    self.assertEqual((code, report["status"]), (2, "inconclusive"))
                    self.assertEqual(report["scope_status"], "unverified")
            for invalid in (None, [], [scope, scope], [scope | {"extra": 1}], [scope | {"positions": [True]}]):
                with self.subTest(scope=invalid):
                    manifest["protocol"]["fixed_token_scopes"] = invalid
                    code, report = invoke()
                    self.assertEqual((code, report["status"]), (2, "inconclusive"))

    def test_registered_input_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_path = root / "input.json"
            input_raw = json.dumps({"schema": "m01-fixed-token-input/0.1", "vocab_size": 8,
                                    "batches": [{"phase": "prefill", "tokens": [{"position": 0, "token_id": 1}]}]}).encode()
            input_path.write_bytes(input_raw)
            digest = hashlib.sha256(input_raw).hexdigest()
            manifest = valid_manifest()
            manifest["workload"]["model_sha256"] = "c" * 64
            manifest["protocol"].update(fixed_token_input_sha256=digest, fixed_token_executable_sha256="d" * 64,
                                        fixed_token_tolerances={"atol": 0, "rtol": 0})
            manifest_raw = json.dumps(manifest).encode()
            manifest_path = root / "manifest.json"
            manifest_path.write_bytes(manifest_raw)
            paths = [root / "cpu.json", root / "cuda.json"]
            for path, backend in zip(paths, ("cpu", "cuda")):
                path.write_text(json.dumps(artifact(backend, [0, 0]) | {"manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                                                                       "input_sha256": digest}))
            command = [sys.executable, "-m", "benchmarks.compare_fixed_token_outputs", *(str(p) for p in paths),
                       "--manifest", str(manifest_path), "--input-file", str(input_path)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            report = json.loads(result.stdout)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(report["input_verification"]["status"], "artifact_checked")
            self.assertEqual(report["input_verification"]["backend_consumption"], "unverified")
            self.assertEqual(report["input_verification"]["phases"]["prefill"]["tokens"], 1)
            for raw in (input_raw + b" ", b"{}"):
                input_path.write_bytes(raw)
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                self.assertEqual((result.returncode, json.loads(result.stdout)["status"]), (2, "inconclusive"))
            invalid_schedule = json.loads(input_raw)
            invalid_schedule["batches"][0]["phase"] = "decode"
            invalid_schedule["batches"][0]["tokens"].append({"position": 1, "token_id": 2})
            input_path.write_text(json.dumps(invalid_schedule))
            manifest["protocol"]["fixed_token_input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            for path, backend in zip(paths, ("cpu", "cuda")):
                row = artifact(backend, [0, 0]) | {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                                                   "input_sha256": manifest["protocol"]["fixed_token_input_sha256"]}
                path.write_text(json.dumps(row))
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertIn("decode batches must contain one token", json.loads(result.stdout)["errors"][0])
