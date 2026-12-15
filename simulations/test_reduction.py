"""Tag lifetime, recurrence and drain checks."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class ReductionTest(unittest.TestCase):
    def test_schedule(self):
        from simulations.reduction import admissions, tile

        for width, latency in product((256, 2560, 9728), (1, 2, 4)):
            count = width // 128
            events = list(admissions(width, latency))
            pending = {}
            for tag, capture, issue, end in events:
                self.assertNotIn(capture, pending)
                pending[capture] = tag
            live = None
            results = []
            accepted = {issue: tag for tag, _, issue, _ in events}
            for cycle in range(events[-1][2] + 1):
                if cycle in accepted:
                    self.assertEqual(live, accepted[cycle])
                    results.append(live)
                    live = None
                if cycle in pending:
                    self.assertIsNone(live)
                    live = pending[cycle]
            self.assertEqual(results, list(range(16 * count)))
            self.assertIsNone(live)
            self.assertEqual(
                tile(width, latency),
                (
                    3 + 16 * (count - 1) * latency + 15 + 8 + latency + 1,
                    16 * (count - 1) * (latency - 1),
                ),
            )

    def test_archive(self):
        from simulations.reduction import run

        self.assertEqual(
            run(), json.loads(Path("experiments/phase2/reduction.json").read_text())
        )
