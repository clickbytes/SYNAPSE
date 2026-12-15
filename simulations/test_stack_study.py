from pathlib import Path
import tempfile
import unittest
import shutil
import subprocess
from simulations.stack_study import build, wave
from simulations.stack_check import verify


@unittest.skipUnless(shutil.which("g++"), "g++ required")
class NativeWave(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.exe = build(Path(cls.temp.name))

    def test_saturated(self):
        for balanced in (True, False):
            r = wave(self.exe, 256, balanced, 8, 224, 1, 1, 1)
            self.assertEqual(r["cycles"], 4096)
            self.assertEqual(r["idle"], 0)
            self.assertEqual(r["peak_words"], 9 if balanced else 2)

    def test_no_spill(self):
        r = wave(self.exe, 512, True, 8, 48, 2, 2, 4)
        self.assertFalse(r["legal"])
        self.assertEqual(r["peak_words"], 10)
        self.assertTrue(wave(self.exe, 512, False, 8, 48, 2, 2, 4)["legal"])

    def test_records(self):
        for length in (256, 512, 768):
            for flag in (True, False):
                wave(self.exe, length, flag, 4, 48, 2, 2, 4)
                data = bytearray((self.exe.parent / "wave.bin").read_bytes())
                data[-12] ^= 1
                with self.assertRaises(ValueError):
                    verify(bytes(data), length, flag, 4, 48, 2, 2, 4)

    def test_bad_operands(self):
        source = self.exe.parent / "bad"
        source.write_bytes(b"bad")
        proc = subprocess.run(
            [
                self.exe,
                "256",
                "0",
                "1",
                "48",
                "1",
                "1",
                "1",
                source,
                self.exe.parent / "none",
            ],
            capture_output=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"operand shape", proc.stderr)
