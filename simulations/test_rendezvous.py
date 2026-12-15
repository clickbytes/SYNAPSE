import json
import unittest
from simulations.rendezvous import ROOT, S, B, boundaries, join, study


class Rendezvous(unittest.TestCase):
    def test_registered(self):
        report = study()
        self.assertEqual(report, json.loads((ROOT / "join.json").read_text()))
        for fee in (0, S // 100):
            rows = [r for r in report["rows"] if r["penalty"] == fee]
            self.assertEqual(sum(r["ready_delta"]["response_sum"] < 0 for r in rows), 4)
            self.assertTrue(all(r["ready_delta"]["first"] >= 0 for r in rows))

    def test_layer_edges(self):
        points = boundaries()
        self.assertEqual(len(points), 36)
        self.assertEqual(join(0, 0, points)["last"], B)
        for i, p in enumerate(points):
            gap = p["serial"]
            self.assertEqual(join(gap, 0, points)["layer"], i + 1)
            self.assertEqual(
                join(gap + 1, 0, points)["layer"], i + 2 if i < 35 else None
            )
            self.assertEqual(
                join(gap, 5, points)["last"] - join(gap, 0, points)["last"], 10
            )
        self.assertEqual(join(2 * S, 0, points)["last"], 3 * S)
        self.assertEqual(
            [join(g, 0, points)["last"] for g in (1, 14767239, 57896054)],
            [116119320, 124602760, 152484446],
        )

    def test_functional_receipt(self):
        import gzip
        from simulations.p1_split import expected, COST

        receipt = json.loads((ROOT / "split7.json").read_text())
        rows = [
            list(map(int, line.split()))
            for line in gzip.decompress((ROOT / "split7.gz").read_bytes()).splitlines()
        ]
        point = boundaries()[6]
        self.assertEqual(receipt["next_pc"], point["next_pc"])
        self.assertEqual(rows, expected(point["next_pc"]))
        self.assertEqual(receipt["sha256"], [r["sha256"] for r in COST["requests"]])
        self.assertEqual(
            receipt["feedback_bytes"], join(14767239, 0, boundaries())["model_bytes"]
        )
