import shutil
import json
import unittest
from simulations.compact import ROOT, synthesize, verify


class RollingTest(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
    )
    def test_control(self):
        self.assertEqual(verify(synthesize(8, compact=True)), 144)
        with self.assertRaises(ArithmeticError):
            verify(synthesize(8, mutation=True, compact=True))

    def test_receipt(self):
        data = json.loads((ROOT / "compact.json").read_text())
        a, b = json.loads((ROOT / "cell-area.json").read_text())["rows"]
        self.assertAlmostEqual(
            data["total"], a["packed"]["area"] + data["joined"]["area"]
        )
        self.assertAlmostEqual(data["reduction"], 1 - data["total"] / b["total"])
        self.assertEqual(
            {(x["bus"], x["stalled"]) for x in data["rows"]},
            {(bus, s) for bus in (32, 64, 128) for s in (False, True)},
        )
        for row in data["rows"]:
            self.assertAlmostEqual(
                row["relative_efficiency"],
                a["total"] * row["r4"] / (data["total"] * row["compact"]),
            )
