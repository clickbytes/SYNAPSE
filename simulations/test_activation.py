"""Replay bank and register contents in physical time."""

import unittest
from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class ActivationTest(unittest.TestCase):
    def test_calendar(self):
        from simulations.activation import schedule

        for r, path, reuse in product((1, 2, 4, 8), (64, 128, 256, 512), (False, True)):
            calendar = []
            prev = [-4] * 16
            for row, k, bank, start, slot, begin, capture, issue in schedule(
                2560, r, path, reuse
            ):
                self.assertGreaterEqual(issue - prev[row], 4)
                prev[row] = issue
                if row % r == 0 and k % 2 == 0:
                    for tick in range(2 * r):
                        calendar.append((start + tick, "w", bank, (row // r, k // 2)))
                if not reuse or row % r == 0:
                    for tick in range(512 // path):
                        calendar.append((begin + tick, "a", slot, k))
                calendar.append((capture, "r", bank, (row // r, k // 2)))
                calendar.append((issue, "i", slot, k))
            used = set()
            content = {}
            for t, op, idx, key in sorted(calendar):
                packed = op in "wr"
                unit = (packed, idx)
                for resource in (unit, op):
                    self.assertNotIn((t, resource), used)
                    used.add((t, resource))
                if op in "wa":
                    content[unit] = key
                else:
                    self.assertEqual(content[unit], key)

    def test_archive(self):
        from simulations.activation import run

        self.assertEqual(
            run(), json.loads(Path("experiments/phase2/activation.json").read_text())
        )
