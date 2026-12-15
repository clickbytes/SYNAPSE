import json
from pathlib import Path
import unittest
from simulations.composition import Genome, Screen, run


class Composition(unittest.TestCase):
    def test_receipt(self):
        actual = run()
        self.assertEqual(
            json.loads(json.dumps(actual)),
            json.loads(Path("experiments/phase2/composition.json").read_text()),
        )
        self.assertEqual(actual["verified"], 33)
        legal = [r for r in actual["rows"] if "overflow" not in r]
        self.assertEqual(len(legal), 224)
        best = [min(r[k] for r in legal) for k in ("request", "first", "last")]
        self.assertFalse(
            any([r[k] for k in ("request", "first", "last")] == best for r in legal)
        )
        self.assertTrue(
            any(
                r["pareto"] and r["genes"]["resident"] and r["genes"]["contexts"] == 3
                for r in legal
            )
        )

    def test_limits(self):
        with self.assertRaises(ValueError):
            Genome(True, False, False, 16, 2, True)
        s = Screen()
        self.assertIn("overflow", s.evaluate(Genome(2, False, True, 64, 3, True)))
        self.assertEqual(
            s.evaluate(Genome(1, True, True, 4, 1, False)),
            s.evaluate(Genome(1, False, True, 4, 1, False)),
        )
