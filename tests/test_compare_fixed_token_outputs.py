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

            def invoke(mutation=None):
                data = json.dumps(manifest).encode()
                manifest_path.write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                for path, backend in zip(paths, ("cpu", "cuda")):
                    row = artifact(backend, [0, 0]) | {"manifest_sha256": digest}
                    if mutation:
                        row.update(mutation)
                    path.write_text(json.dumps(row))
                result = subprocess.run([sys.executable, "-m", "benchmarks.compare_fixed_token_outputs",
                    *(str(path) for path in paths), "--manifest", str(manifest_path)], capture_output=True, text=True, timeout=10)
                return result.returncode, json.loads(result.stdout)

            code, report = invoke()
            self.assertEqual((code, report["scope_status"]), (0, "undeclared"))
            self.assertEqual(report["scientific_acceptance"], "unverified")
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
