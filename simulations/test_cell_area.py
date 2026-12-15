"""Check the frozen area crossover without a local technology install."""

import json
import unittest
from simulations.cell_area import ROOT, library


class CellAreaTest(unittest.TestCase):
    def test_digest(self):
        with self.assertRaises(ValueError):
            library(ROOT / "rank.json")

    def test_crossover(self):
        d = json.loads((ROOT / "cell-area.json").read_text())
        a, b = d["rows"]
        for x in (a, b):
            self.assertEqual(x["packed"]["cells"]["DFF_X1"], 2 * x["r"] * 1680)
            self.assertAlmostEqual(
                x["total"], x["packed"]["area"] + x["joined"]["area"]
            )
        ranks = json.loads((ROOT / "rank.json").read_text())
        pairs = [
            p
            for row in ranks["rows"]
            if row["bus"] == 128 and row["stalled"]
            for p in row["pairs"]
        ]
        self.assertEqual(len(pairs), 114)
        for i, area in enumerate(d["common_area"]):
            ratios = [
                (x * (a["total"] + area)) / (y * (b["total"] + area)) for x, y in pairs
            ]
            self.assertAlmostEqual((max if i == 0 else min)(ratios), 1)
