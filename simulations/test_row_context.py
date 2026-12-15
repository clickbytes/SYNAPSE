"""Reconstruct physical slot contents and port occupancy in time order."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class RowContextTest(unittest.TestCase):
    def test_ports(self):
        from simulations.row_context import events

        for width, r, shared in product(
            (256, 2560, 4096, 9728), (1, 2, 4, 8), (True, False)
        ):
            writes = set()
            reads = set()
            ready = [0] * 16
            log = []
            for row, k, slot, start, capture, issue in events(width, r, shared):
                self.assertGreaterEqual(issue, ready[row])
                ready[row] = issue + 4
                if start is not None:
                    for tick in (start, start + 1):
                        self.assertNotIn(tick, writes)
                        writes.add(tick)
                    log.append((start, slot, row, k // 2, -1))
                self.assertNotIn(capture, reads)
                reads.add(capture)
                log.append((capture, slot, row, k // 2, k % 2))
            if shared:
                self.assertFalse(reads & writes)
            slots = {}
            for tick, slot, row, block, op in sorted(log):
                if op == -1:
                    self.assertNotIn(slot, slots)
                    slots[slot] = (tick + 2, row, block)
                else:
                    valid, a, b = slots[slot]
                    self.assertGreaterEqual(tick, valid)
                    self.assertEqual((row, block), (a, b))
                    if op:
                        del slots[slot]
            self.assertFalse(slots)

    def test_archive(self):
        from simulations.row_context import run

        self.assertEqual(
            run(), json.loads(Path("experiments/phase2/row-context.json").read_text())
        )
