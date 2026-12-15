"""Replay simultaneous capture and consumption against an FP32 scoreboard."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class PortTest(unittest.TestCase):
    def test_data(self):
        from simulations.port_budget import beats, service
        import numpy as np

        for mode, width, n in product(
            ("shared", "separate", "forward"), (128, 256, 512), (1, 3, 608)
        ):
            source = np.random.default_rng(42).standard_normal(
                n * 256, dtype=np.float32
            )
            lanes = width // 4
            output = []
            writes = {}
            reads = {}
            for tag, w, r in beats(n, mode, width):
                index = 0 if mode == "forward" else tag % 512
                writes[w] = (index, source[tag : tag + lanes])
                reads[r] = index
            if mode == "shared":
                self.assertFalse(writes.keys() & reads.keys())
            live = {}
            for t in range(service(n, mode, width) - 1):
                if t in reads:
                    output.append(live.pop(reads[t]))
                if t in writes:
                    idx, data = writes[t]
                    self.assertNotIn(idx, live)
                    live[idx] = data.copy()
            self.assertFalse(live)
            np.testing.assert_array_equal(np.concatenate(output), source)

    def test_archive(self):
        from simulations.port_budget import run

        self.assertEqual(
            run(), json.loads(Path("experiments/phase2/port-budget.json").read_text())
        )
