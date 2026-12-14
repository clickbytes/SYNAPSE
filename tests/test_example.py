"""Evidence for the example claim C-0001. Removed with the worked example."""

import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import example_estimate as E  # noqa: E402


class Example(unittest.TestCase):
    def test_saved_table_is_reproduced(self):
        with open(E.OUT, encoding="utf-8") as f:
            saved = f.read().replace("\r\n", "\n").split("\n")
        fresh = E.table().split("\n")
        for row, (a, b) in enumerate(zip(saved, fresh), start=1):
            self.assertEqual(a, b, "row %d of analysis/results/example.csv differs from a fresh run" % row)
        self.assertEqual(len(saved), len(fresh))

    def test_estimate_is_within_four_standard_errors(self):
        draws = E.DRAWS[-1]
        p = math.pi / 4
        standard_error = 4 * math.sqrt(p * (1 - p) / draws)
        self.assertLess(abs(E.estimate(draws) - math.pi), 4 * standard_error)


if __name__ == "__main__":
    unittest.main()
