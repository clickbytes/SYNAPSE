import shutil
import json
import unittest
from simulations.depth import DESIGNS, ROOT, evaluate


class DepthTest(unittest.TestCase):
    def test_partition(self):
        data = json.loads((ROOT / "depth.json").read_text())
        self.assertEqual(len(data["rows"]), 6)
        for row in data["rows"]:
            self.assertEqual(row["designs"].keys(), DESIGNS.keys())
            for x in row["designs"].values():
                self.assertEqual(
                    x["cycles"],
                    data["fixed"]
                    + sum(
                        x[k]
                        for k in "drain blocked masked activation weight issued".split()
                    ),
                )
                self.assertEqual(x["issued"], 125696000)
                if not row["stalled"]:
                    self.assertEqual(x["masked"], 0)

    @unittest.skipUnless(shutil.which("g++"), "requires g++")
    def test_wrap(self):
        base = (5, 256, 144, 8, 64, 128, 1, 1, 0, 0, 0, 0, 1)
        cases = [base, *(base + (i,) for i in range(9))]
        results = evaluate(cases, account=True)
        self.assertEqual(results[base], results[base + (0,)])
        for (
            cycles,
            early,
            drain,
            blocked,
            masked,
            activation,
            weight,
            issued,
            denied,
        ) in results.values():
            self.assertEqual(issued, 160)
            self.assertEqual(
                cycles, drain + blocked + masked + activation + weight + issued
            )
            self.assertLessEqual(denied, cycles - issued)
