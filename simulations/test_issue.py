"""Exercise the synthesized issue tracker without model weights."""

import importlib.util
import shutil
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("gguf")
    and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class IssueTest(unittest.TestCase):
    def test_orders(self):
        from simulations.issue import Machine, synthesize, synthetic

        m = Machine(synthesize(0, issue=True))
        # Synthesis may leave an unused mux input undefined. Require a hard
        # failure if such a bit ever drives an observable output.
        original = m.ports["issue"]
        m.ports["issue"] = ["x"]
        with self.assertRaisesRegex(ArithmeticError, "undefined"):
            synthetic(m, 2560, 4)
        m.ports["issue"] = original
        for width in (2560, 4096, 9728):
            for r in (4, 8):
                self.assertEqual(synthetic(m, width, r)["issues"], 16 * width // 128)
        with self.assertRaisesRegex(ArithmeticError, "retirement"):
            synthetic(Machine(synthesize(0, issue=True, early=True)), 2560, 4)
