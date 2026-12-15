"""Small packed P1 rotation check without GGUF or model files."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class RotationTest(unittest.TestCase):
    def test_strides(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "rotation.exe"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O3",
                    "-ffp-contract=off",
                    Path(__file__).with_name("rotation_check.cpp"),
                    "-o",
                    exe,
                ],
                check=True,
            )
            subprocess.run([exe, Path(tmp) / "weights.bin"], check=True)
