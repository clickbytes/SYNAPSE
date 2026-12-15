import json
import unittest
from simulations.step_budget import ROOT, run


class Budget(unittest.TestCase):
    def test_sweep(self):
        rows = run()
        self.assertEqual(len(rows), 272)
        self.assertEqual(rows, json.loads((ROOT / "step-budget.json").read_text()))
        for r in rows:
            self.assertLessEqual(sum(r["storage"].values()), 4194304)
            self.assertEqual(r["cycles"], r["non_kv"] + r["kv"])
            self.assertAlmostEqual(
                r["cycles"] * (1 + r["area_headroom_ratio"]),
                r["cycles"] + r["saved"],
                delta=0.00001,
            )
            if r["remote_lanes"]:
                self.assertEqual(
                    r["energy_headroom_link_bytes"], 36 * 8192 * (r["n"] - 4)
                )
            if r["remote_lanes"] == 64 and r["n"] == 4096:
                self.assertEqual(r["saved"] > 0, r["central_lanes"] == 128)
