"""Optional Yosys/gguf regression on independent synthetic bytes."""

import importlib.util
import shutil
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("gguf")
    and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires gguf and Yosys",
)
class PackedTest(unittest.TestCase):
    def test_select_and_corrupt(self):
        import numpy as np
        from gguf import GGMLQuantizationType as Type
        from simulations.operand_check import check, synthesize

        for six, kind, stride in [(False, Type.Q4_K, 144), (True, Type.Q6_K, 210)]:
            data = np.random.default_rng(42).integers(256, size=(3, stride), dtype="u1")
            if six:
                data[:, -2:] = [0, 60]
            else:
                data[:, :4] = [0, 60, 0, 56]
            for lanes in (1, 16):
                with self.subTest(kind=kind, lanes=lanes):
                    net = synthesize(six, lanes)
                    self.assertEqual(check(net, data, kind, lanes)["values"], 768)
                    net["ports"]["products"]["bits"][0] = "0"
                    with self.assertRaises(AssertionError):
                        check(net, data, kind, lanes)
