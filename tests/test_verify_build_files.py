import hashlib
import tempfile
import unittest
from pathlib import Path

from benchmarks.verify_build_files import verify_build_files


class TestVerifyBuildFiles(unittest.TestCase):
    def test_hash_change_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            executable = root / "llama-bench.exe"
            library = root / "ggml.dll"
            files = []
            for path, data in ((executable, b"exe"), (library, b"dll")):
                path.write_bytes(data)
                files.append({"path": path.name, "sha256": hashlib.sha256(data).hexdigest()})
            valid = verify_build_files(root, files)
            library.write_bytes(b"changed")
            invalid = verify_build_files(root, files)
            self.assertNotEqual(valid["status"], invalid["status"])

    def test_invalid_paths_cannot_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            expected = hashlib.sha256(b"data").hexdigest()
            (root / "valid.dll").write_bytes(b"data")
            good = verify_build_files(root, [{"path": "valid.dll", "sha256": expected}])
            for path in ("../valid.dll", r"..\valid.dll", r"C:valid.dll", "/valid.dll", "valid.dll:stream"):
                with self.subTest(path=path):
                    try:
                        invalid = verify_build_files(root, [{"path": path, "sha256": expected}])
                    except ValueError:
                        continue
                    self.assertNotEqual(invalid["status"], good["status"])

    def test_slash_variants_cannot_double_count_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bin").mkdir()
            (root / "bin" / "same.dll").write_bytes(b"data")
            digest = hashlib.sha256(b"data").hexdigest()
            report = verify_build_files(root, [
                {"path": "bin/same.dll", "sha256": digest},
                {"path": r"bin\same.dll", "sha256": digest},
            ])
            self.assertEqual(report["status"], "failed")
            self.assertIn("aliased", report["files"][1]["error"])
