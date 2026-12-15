"""Independent boundary counts with early DMA slot release."""

from pathlib import Path
import tempfile
import subprocess
import shutil
import unittest


@unittest.skipUnless(shutil.which("g++"), "requires C++20")
class RankTest(unittest.TestCase):
    def test_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "rank.exe"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-DP1_TRACE_BOUNDARIES",
                    Path(__file__).with_name("resident.cpp"),
                    "-o",
                    exe,
                ],
                check=True,
            )
            for bus, arrivals, retired in [
                (32, [732, 1464, 2196, 2928], [1237, 1976, 2706, 3436]),
                (128, [192, 384, 861, 1346], [700, 1186, 1673, 2159]),
            ]:
                result = subprocess.run(
                    [exe],
                    input=f"4 2560 144 4 128 {bus} 1 1 1 1 1 1\n",
                    text=True,
                    capture_output=True,
                    check=True,
                )
                for label, expected in [("arrival", arrivals), ("retire", retired)]:
                    self.assertEqual(
                        [
                            int(line.split()[1])
                            for line in result.stderr.splitlines()
                            if line.startswith(label)
                        ],
                        expected,
                    )
                self.assertEqual(int(result.stdout.split()[0]), retired[-1] + 3)
