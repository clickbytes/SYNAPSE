import unittest
from simulations.rejoin_core import run, workloads, ACTIONS
from simulations.rejoin_policy import nearest, order, train, choose
from simulations.rejoin_study import evaluate, regress, qualify, pareto


class Resumption(unittest.TestCase):
    def test_primary(self):
        self.assertEqual(regress(), 96)

    def test_no_future(self):
        earlier = (16, 0, 1, 10000)
        later = (16, 0, 2, 10000)
        for action in ACTIONS:
            a = run(earlier, action, trace=True)
            b = run(later, action, trace=True)
            self.assertEqual(a["state"], b["state"])
            self.assertEqual(a["log"], b["log"])
            self.assertNotEqual(a["arrival"], b["arrival"])

    def test_cursor(self):
        case = (16, 512, 1, 16)
        for a in ACTIONS:
            r = run(case, a, paid=True, trace=True)
            cursor = [0] * 4
            clock = 0
            for event in r["log"]:
                self.assertEqual(clock, event["start"])
                clock += event["cycles"]
                if event["kind"] != "execution":
                    continue
                start, stop = event["pc"]
                for i, pos in zip(event["lanes"], event["ages"], strict=True):
                    self.assertEqual(cursor[i], 697 * pos + start)
                    cursor[i] += stop - start
            self.assertEqual(cursor, [2091] * 4)
            self.assertEqual(clock, r["end"])
            self.assertEqual(r["cycles"]["lookup"], 16)

    def test_paid(self):
        d = evaluate("train", (8, 512, 1, 16))
        for a in ACTIONS:
            self.assertEqual(d["fixed"][a]["model"], d["paid"][a]["model"])
            self.assertEqual(d["paid"][a]["control"] - d["fixed"][a]["control"], 16)
        self.assertLess(d["fixed"]["J"]["model"], d["fixed"]["S"]["model"])

    def test_disjoint(self):
        ids = [set(workloads(k)) for k in ("train", "validation", "test")]
        self.assertEqual([len(x) for x in ids], [256, 64, 96])
        self.assertEqual(len(set.union(*ids)), 416)
        with self.assertRaises(ValueError):
            train([{"split": "test"}])
        with self.assertRaises(ValueError):
            run((16, 128, 1, 2), "unknown")

    def test_table(self):
        rows = [[8, 0, 0, 1, "F"], [16, 0, 0, 1, "R"], [8, 0, 0, 3, "J"]]
        self.assertEqual(nearest(rows, (12, 0, 0, 2)), "F")
        self.assertEqual(nearest(rows, (8, 0, 0, 3)), "J")
        self.assertEqual(nearest(rows, (8, 128, 0, 3)), "F")
        self.assertEqual(
            choose({"F": [(1, -2, -3), (1, -4, -1)], "J": [(1, -3, -1)]}), "J"
        )
        self.assertEqual(choose({"F": [(1, -2, -3)], "J": [(1, -2, -3)]}), "F")
        self.assertEqual(order([1, 2, 3], 17), order([1, 2, 3], 17))
        self.assertEqual(set(order([1, 2, 3], 17)[:3]), {1, 2, 3})

    def test_gates(self):
        base = dict(intervals=[101, 100, 100], end=100, model=12)
        solo = dict(intervals=[100, 100, 100])
        x = dict(intervals=[100, 105, 105], end=105, model=8)
        self.assertTrue(qualify(x, base, solo)["qualified"])
        self.assertFalse(qualify(dict(x, end=106), base, solo)["qualified"])
        self.assertFalse(
            qualify(dict(x, intervals=[101, 105, 105]), base, solo)["joint"]
        )
        self.assertEqual(
            pareto(dict(first=x, alt=dict(x), worse=dict(x, end=106))), ["first", "alt"]
        )
