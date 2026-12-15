"""Independent four-tile timing fixtures and whole request reproduction."""

from importlib.util import find_spec
from pathlib import Path
import json
import shutil
import unittest


@unittest.skipUnless(find_spec("gguf") and shutil.which("g++"), "requires gguf and g++")
class ResidentTest(unittest.TestCase):
    def test_retirement(self):
        from simulations.resident import evaluate

        cases = [(4, 2560, 144, 4, 128, bus, 1, j) for bus in (32, 128) for j in (0, 1)]
        rows = evaluate(cases)
        self.assertEqual([rows[k][0] for k in cases], [3440, 3440, 2235, 2163])
        self.assertEqual([rows[k][1] for k in cases[:3]], [0, 0, 0])

    def test_request(self):
        from simulations.resident import run

        data = run()
        self.assertEqual(
            data, json.loads(Path("experiments/phase2/resident.json").read_text())
        )
        self.assertEqual(data["controls"], 36)
        for row in data["rows"]:
            for mode in row["pair"]:
                self.assertEqual(mode["prefill"] + mode["decode"], mode["total"])
