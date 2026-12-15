import unittest
from simulations.sharing_interrupt import run, study, layers, breakdown
from simulations.sharing_tiles import Machine
from simulations.sharing_service import account
from simulations.sharing_replay import audit, load
from simulations.sharing_fragments import instructions, plan
from simulations.sharing_view import render, OUTPUT


class InterruptTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(len(layers()), 37)
        for h in (
            Machine("packed", 8, rows=8),
            Machine("decoded", 64, rows=8, store=2048),
        ):
            for ages in ((0,), (1, 0, 2), (2, 2, 2, 2)):
                rows = breakdown(h, ages)
                self.assertEqual(sum(r[2] for r in rows), account(h, ages)["cycles"])
                self.assertEqual((rows[0][0], rows[-1][1]), (0, 697))
                for a, b in zip(rows, rows[1:]):
                    self.assertEqual(a[1], b[0])

    def test_suspend(self):
        h = Machine("packed", 32, rows=8)
        row = run(h, (1, 4), 4, trace=True)
        self.assertEqual(row["suspended"], 85)
        self.assertEqual(row["cycles"]["save"], 4098)
        self.assertEqual(row["descriptor_bytes"], 384)
        self.assertEqual(row["cycles"]["scan"], 71220)
        self.assertEqual(sum(r["cycles"] for r in row["log"]), row["makespan"])
        pauses = [e for e in row["log"] if e["kind"] == "save"]
        self.assertEqual(len(pauses), 1)
        self.assertGreaterEqual(pauses[0]["start"], row["arrival"])

    def test_endpoints(self):
        for transfer, number in [(False, 24), (True, 23)]:
            data = study(transfer)
            self.assertEqual(data["wins"], number)
            self.assertEqual(data["protected"], 30 if transfer else 32)
            for x in data["cases"]:
                self.assertEqual(x["kv"], 10616832)
                self.assertEqual(x["scan_bytes"], 7292928)

    def test_route_corruption(self):
        group = load("private")["group"]
        for name in ("mixed", "suspended"):
            plan_rows, _ = plan(name)
            with self.assertRaises(ValueError):
                list(instructions(plan_rows[:-1], group["inputs"]))
            with self.assertRaises(ValueError):
                list(instructions([(0, 697, [1, 1]), *plan_rows], group["inputs"]))

    def test_fingerprints(self):
        p = load("private")
        fr = load("fragments")
        audit(p, fr)
        fr["results"]["suspended"]["hashes"]["logits"][1] = "bad"
        with self.assertRaisesRegex(ValueError, "fragment hashes"):
            audit(p, fr)

    def test_dashboard(self):
        self.assertEqual(render(), OUTPUT.read_text(encoding="utf8"))
