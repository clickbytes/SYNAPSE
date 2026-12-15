import json
import unittest
from simulations.precision import run
from simulations.half_audit import ROOT, check_metrics


class Precision(unittest.TestCase):
    def test_numeric(self):
        actual = run()
        self.assertEqual(actual["capacity"], 8)
        self.assertEqual(actual["conversions"], 255999)
        self.assertEqual(len(actual["checks"]), 10)

    def test_regression(self):
        data = json.loads((ROOT / "half/check.json").read_text())
        check_metrics(data)
        self.assertEqual(len(data["strict_failures"]), 5)
        for key in ("tokens", "argmax"):
            data[key][0] += 1
            with self.assertRaises(ValueError):
                check_metrics(data)
            data[key][0] -= 1
