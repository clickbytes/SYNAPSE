import shutil
import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class ContinuousTest(unittest.TestCase):
    def test_boundary(self):
        from simulations.joined import build, sequence

        store = build(4, 128)
        for policy, cycles in (("drain", 2006), ("activation", 2006), ("both", 1943)):
            case = sequence(store, 4, 128, 2560, False, 4, policy)
            self.assertEqual(case["cycles"], cycles)
            self.assertEqual(len(case["boundaries"]), 4)
            self.assertEqual(case["early_weight_beats"], 69 if policy == "both" else 0)
            self.assertEqual(case["early_activation_chunks"] > 0, policy != "drain")
        with self.assertRaises(ValueError):
            sequence(store, 4, 128, 2560, False, 0, "both")
