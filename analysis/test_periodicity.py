import json
import unittest
from copy import deepcopy

from analysis.periodicity import BASE, compare, controls, first_repeat


class PeriodicityTests(unittest.TestCase):
    def test_matched(self):
        ids = [1000 + i % 997 for i in range(1184)]
        proposal = controls(ids)
        self.assertEqual(proposal["chunks"], [512, 256])
        self.assertEqual(len(proposal["cases"]), 12)
        self.assertEqual(proposal["cases"][0]["ids"], ids)
        for offset in (0, 10000, 20000):
            cases = {c["treatment"]: c["ids"] for c in proposal["cases"]
                     if c["prefix_offset"] == offset}
            original = cases["periodic"]
            for name, tokens in cases.items():
                self.assertEqual(tokens[:997], original[:997])
                self.assertEqual(tokens[1152:], ids[1152:])
                if name == "unique":
                    self.assertIsNone(first_repeat(tokens[:1152]))
                else:
                    self.assertEqual(first_repeat(tokens[:1152]), 997)
                    self.assertCountEqual(tokens[997:1152], original[997:1152])
            self.assertNotEqual(cases["reverse"][1151], original[1151])
            self.assertEqual(cases["reverse_keep_last"][1151], original[1151])
            self.assertNotEqual(cases["reverse_keep_last"], original)
        self.assertEqual(first_repeat([9, 2, 2, 3]), 2)
        with self.assertRaises(ValueError):
            controls(ids[:-1])

    def test_endpoint_corruption(self):
        expected = json.loads((BASE / "endpoint-audit.json").read_text())
        compare(deepcopy(expected), expected)
        for mutate in (
            lambda x: x["rows"].pop(),
            lambda x: x["rows"].__setitem__(1, x["rows"][0]),
            lambda x: x["rows"][0].update(accepted=1),
            lambda x: x["rows"][0].update(rmse=float("nan")),
            lambda x: x["rows"][0]["top"].pop("cpu"),
            lambda x: x.update(first_repeat_zero_based=998),
            lambda x: x["excess"].update(decode=0.0),
        ):
            bad = deepcopy(expected)
            mutate(bad)
            with self.assertRaises(ValueError):
                compare(bad, expected)
