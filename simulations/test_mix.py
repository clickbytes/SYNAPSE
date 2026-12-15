import json
import unittest
from simulations.mix import ROOT, mix, run, totals
from simulations.p1_view import render


class MixTest(unittest.TestCase):
    def test_sweep(self):
        data = run()
        self.assertEqual(data, json.loads((ROOT / "mix.json").read_text()))
        self.assertEqual([x["first_win"][50] for x in data["sweep"]], [1, 36, 77])
        self.assertEqual(data["sweep"][0]["ties"], 101)
        self.assertEqual(mix(data["totals"], 50, 0), [505 * 6930000] * 2)
        for q in (0, 100):
            col = 0 if q else 2
            self.assertEqual(
                mix(data["totals"], q, 100),
                [10000 * x for x in data["totals"][col + 1]],
            )

    def test_missing_phase(self):
        data = json.loads((ROOT / "enable-cost.json").read_text())
        data["rows"][0]["pairs"].pop()
        with self.assertRaises(ValueError):
            totals(data)

    def test_page(self):
        page = render(ROOT / "p1")
        self.assertIn('id="mixPlot"', page)
        self.assertNotIn("=DATA;", page)
