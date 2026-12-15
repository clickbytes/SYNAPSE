import unittest
from decimal import Decimal
from simulations.stack_area import account, cost
from simulations.writeback import contrast


class StackCost(unittest.TestCase):
    def test_account(self):
        d = dict(
            num_cells_by_type={"DFF_X1": 32, "$scopeinfo": 2, "AND": 5},
            num_cells=39,
            num_memories=0,
            area=69,
        )
        a = {"DFF_X1": Decimal(2), "AND": Decimal(1)}
        self.assertEqual(account(d, a, 1)["area"], 69)
        for k, v in (("num_memories", 1), ("area", 70), ("num_cells", 40)):
            with self.assertRaises(ArithmeticError):
                account({**d, k: v}, a, 1)
        with self.assertRaises(ArithmeticError):
            account(d, a, 2)

    def test_joint_accounting(self):
        def screen(t):
            return dict(
                points=[
                    dict(
                        words=w,
                        issue=2,
                        adder=4,
                        delta=-1,
                        forward={"cycles": t},
                        balanced={"cycles": t - 1},
                    )
                    for w in (48, 224)
                ]
            )

        screens = dict(single=screen(11), parity=screen(9), dual=screen(6))
        comparison = contrast(screens)
        self.assertTrue(comparison["strict_both"])
        area = {
            k: {str(w): {"area": v} for w in (48, 224)}
            for k, v in zip(screens, (4, 5, 8))
        }
        rows = cost(area, dict(comparison=comparison))
        self.assertFalse(any(r["parity_strict"] for r in rows))
        self.assertEqual(rows[1]["min_clock_ratio"]["parity"], 1)
        with self.assertRaises(ValueError):
            cost(area, dict(comparison=dict(points=[])))

        with self.assertRaises(ValueError):
            cost(area, dict(comparison=dict(points=comparison["points"][1:] * 2)))

    def test_unmatched(self):
        a = dict(
            words=224,
            issue=2,
            adder=4,
            forward={"cycles": 9},
            balanced={"cycles": 8},
            delta=-1,
        )
        with self.assertRaises(ValueError):
            contrast(dict(single={"points": [a]}, dual={"points": [{**a, "issue": 1}]}))
