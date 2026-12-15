import json
import unittest
from simulations.profiles import ROOT, run


class Profiles(unittest.TestCase):
    def test_envelope(self):
        data = list(run())
        self.assertEqual(data, json.loads((ROOT / "profiles.json").read_text()))
        designs = json.loads((ROOT / "composition.json").read_text())["rows"]
        for result in data:
            self.assertEqual(len(result["records"]), 224)
            self.assertEqual(result["common"], [137, 167])
            for v in result["records"]:
                r = designs[v["index"]]
                g = r["genes"]
                for rows, width in [
                    (v["prompt_policy"][0], v["prompt_policy"][2]),
                    (v["prompt_policy"][1], 1),
                    v["first_policy"][2:],
                    v["last_policy"][2:],
                ]:
                    self.assertLessEqual(rows, g["rows"])
                    self.assertLessEqual(width, g["contexts"])
                self.assertLessEqual(r["allocated"], 4194304)
                self.assertLessEqual(v["request"], r["request"])
        self.assertEqual(
            data[1]["minima"]["request"] - data[0]["minima"]["request"], 84305
        )
