"""Regression for the phase sweep and generic enable truth tables."""

from importlib.util import find_spec
from pathlib import Path
import json
import shutil
import unittest


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class EnableTest(unittest.TestCase):
    def test_receipt(self):
        from simulations.enable_cost import run

        actual = run()
        frozen = json.loads(Path("experiments/phase2/enable-cost.json").read_text())
        self.assertEqual(actual["rows"], frozen["rows"])
        for row in actual["rows"]:
            self.assertEqual(len(row["pairs"]), 693 if row["stalled"] else 9)
            self.assertTrue(all(b <= a for a, b in row["pairs"]))
