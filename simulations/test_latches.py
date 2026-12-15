"""Audit lifetimes independently of scheduler resource clocks."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class LatchesTest(unittest.TestCase):
    def test_ownership(self):
        from simulations.latches import schedule

        for p, d, early, mac in product((1, 2), (1, 2), (False, True), (2, 4)):
            events = list(schedule(608, p, d, early, mac))
            self.assertEqual(len(events), 608)
            for i, (r, a, b, end) in enumerate(events):
                self.assertLessEqual(r + 2, a)
                self.assertLessEqual(a + 2, b)
                self.assertEqual(b + mac, end)
                if i:
                    x, y, _, z = events[i - 1]
                    self.assertTrue(r >= x + 2 and a >= y + 2 and b >= z)
                if i >= p:
                    old = events[i - p]
                    self.assertGreaterEqual(r, old[1] + 2 if early else old[3])
                if i >= d:
                    self.assertGreaterEqual(a, events[i - d][3])

    def test_archive(self):
        from simulations.latches import run

        self.assertEqual(
            run(), json.loads(Path("experiments/phase2/latches.json").read_text())
        )
