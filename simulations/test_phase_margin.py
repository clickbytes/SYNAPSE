import json
import unittest
from simulations.phase_margin import ROOT, summarize


class PhaseMarginTest(unittest.TestCase):
    def test_receipt(self):
        data = json.loads((ROOT / "phase-margin.json").read_text())
        rows = data["rows"]
        self.assertEqual(len(rows), 693)
        self.assertEqual(summarize(rows), data["summary"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[0][4] += 1
        with self.assertRaises(ArithmeticError):
            summarize(rows)

    def test_frequency_loss(self):
        rows = json.loads((ROOT / "phase-margin.json").read_text())["rows"]
        rows[-1][4] = rows[-1][3]
        summary = summarize(rows)
        self.assertEqual(summary["equal"], 692)
        self.assertEqual(summary["derated"], 692)
        self.assertLess(summary["minimum"], 0)
