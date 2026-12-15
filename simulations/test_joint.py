from importlib.util import find_spec
from pathlib import Path
import json
import shutil
import unittest


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class JointTest(unittest.TestCase):
    def test_receipt(self):
        from simulations.joint import run

        d = run()
        self.assertEqual(
            d, json.loads(Path("experiments/phase2/joint.json").read_text())
        )
        self.assertEqual(len(d["rows"]), 48)
        self.assertEqual(sum(r["pareto"] for r in d["rows"]), 9)

    def test_delayed_release(self):
        from simulations.joint import Delivery

        d = Delivery(4, 64, 16)
        for t in range(32):
            self.assertEqual(d.tick(t, 0), t >= 8)
        self.assertEqual(d.loaded, 2)
        self.assertTrue(d.tick(32, 4))
        self.assertEqual(d.log, [(0, 8), (8, 16), (32, 40)])
        self.assertFalse(d.tick(33, 8))
        self.assertTrue(d.tick(40, 8))
