import json
import shutil
import unittest
from simulations.forward import replay, ROOT


class IngressTest(unittest.TestCase):
    def test_controls(self):
        ref = json.loads((ROOT / "cone.json").read_text())
        data = json.loads((ROOT / "ingress.json").read_text())
        self.assertEqual(data["cycles"][:3], ref["cycles"])
        self.assertEqual(
            data["mapping"]["cells"]["DFF_X1"]
            - ref["ablation_mapping"]["cells"]["DFF_X1"],
            1025,
        )
        self.assertAlmostEqual(
            data["relative_efficiency"],
            data["cycles"][0]
            * ref["rows"][0]["area"]
            / (data["cycles"][3] * data["row"]["area"]),
        )

    @unittest.skipUnless(
        shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
    )
    def test_stalled_overwrite(self):
        with self.assertRaisesRegex(ArithmeticError, "forwarded block"):
            replay(8, 64, True, ablate=True, ingress=True)
