"""Exercise the flattened design, including a wrong bank with valid counts."""

from importlib.util import find_spec
import shutil
import unittest


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class JoinedTest(unittest.TestCase):
    def test_alignment(self):
        from simulations.joined import build, tile

        store = build(4, 128)
        self.assertEqual(tile(store, 4, 128, 2560, True), 506)
        # Freeze the data selector only. Control and counts still run normally.
        store.m.ports["bank"] = ["0"]
        with self.assertRaisesRegex(ArithmeticError, "activation"):
            tile(store, 4, 128, 2560, True)
