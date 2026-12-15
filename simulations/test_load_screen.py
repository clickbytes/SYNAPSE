import json
import unittest
from simulations.load_screen import ROOT, interpolate


class LoadTest(unittest.TestCase):
    def test_interpolation(self):
        table = ("rise", [0, 2], [1, 5], [[0, 4], [4, 12]])
        self.assertEqual(interpolate(table, 1, 3), 5)
        self.assertEqual(interpolate(table, 2, 5), 12)
        for args in ((1, 6), (1, 0), (-1, 2), (3, 2)):
            with self.assertRaises(ValueError):
                interpolate(table, *args)

    def test_screen(self):
        rows = json.loads((ROOT / "load-screen.json").read_text())
        self.assertEqual(
            [(x["r"], x["load_ff"]) for x in rows], [(4, 2), (4, 10), (8, 2), (8, 10)]
        )
        for x in rows:
            self.assertGreater(x["worst_ff"], x["limit_ff"])
            self.assertEqual(sum(x["over"].values()), 34 if x["r"] == 4 else 42)
            if x["r"] == 8:
                self.assertIsNone(x["ready_ps"])
                driver = x["first_overloaded_ready_driver"]
                self.assertGreater(driver["load_ff"], driver["limit_ff"])
        self.assertLess(rows[0]["ready_ps"], rows[1]["ready_ps"])
