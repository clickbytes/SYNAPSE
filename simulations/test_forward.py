import json
import shutil
import unittest
from simulations.forward import DESIGNS, ROOT, replay, report


class ForwardTest(unittest.TestCase):
    def test_receipt(self):
        data = json.loads((ROOT / "forward.json").read_text())
        self.assertEqual(report(data["traces"], data["mapping"]), data)
        self.assertEqual(data["pairs"], 693)
        for mapping in data["mapping"]:
            self.assertGreaterEqual(
                sum(v for k, v in mapping["cells"].items() if k.startswith("DFF")),
                8192 + 1680 * 9 + 1,
            )

    @unittest.skipUnless(
        shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
    )
    def test_replay(self):
        data = json.loads((ROOT / "forward.json").read_text())
        self.assertEqual([replay(*d) for d in DESIGNS], data["traces"])
        with self.assertRaisesRegex(ArithmeticError, "forwarded block"):
            replay(8, 64, True)
