import unittest
from simulations.layer_engine import (
    ENGINEERING,
    TRAIN,
    Chip,
    layers,
    stack,
    space,
    total,
    FIELDS,
)
from simulations.layer_policy import Runtime, route_cost, train


class Accounting(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(len(set(space())), 192)
        for k in ("00001000", "1", "aaaaaaaa"):
            with self.assertRaises(ValueError):
                Chip.parse(k)
        with self.assertRaises(ValueError):
            stack(space()[0], ENGINEERING[0], capacity=100)
        with self.assertRaises(ValueError):
            stack(space()[0], (*ENGINEERING[0][:-1], 1))
        self.assertEqual(len(set(TRAIN)), 4)

    def test_clocks(self):
        for case in ENGINEERING:
            for depth, key in zip(
                (1, 2, 4, 36), ("00000000", "10111111", "11011011", "11111111")
            ):
                slow = stack(key, case, depth, True)
                self.assertEqual(total(slow), total(stack(key, case, depth)))
                for row in slow:
                    tick = 0
                    for event in row["events"]:
                        self.assertEqual(tick, event["start"])
                        tick = event["end"]
                    self.assertEqual(tick, row["cycles"])
                    for name in FIELDS[1:]:
                        self.assertEqual(sum(e[name] for e in row["events"]), row[name])

    def test_work(self):
        tensors = layers()[0].values()
        w = sum(x["bytes"] for x in tensors if len(x["shape"]) == 2)
        g = sum(x["bytes"] for x in tensors) - w
        dense = sum(
            a * b for a, b in (x["shape"] for x in tensors if len(x["shape"]) == 2)
        )
        case = ("prefill", 2, 3, 2, 32, 2)
        for key in space():
            chip = Chip.parse(key)
            row = stack(key, case, 1)[0]
            self.assertEqual(row["macs"], 6 * dense + 2 * 8192 * 12)
            self.assertEqual(
                row["backing"],
                (1 if chip.reuse else 6) * w
                + (1 if chip.threads else 2) * g
                + 2048 * 2 * 2 * (3 + 12),
            )

    def test_transition(self):
        rt = Runtime("11011011")
        a = rt.apply("S2", ENGINEERING)
        self.assertEqual(a["switches"], 36)
        self.assertGreater(
            a["overhead"], sum(route_cost(layer, 128) for layer in layers())
        )
        self.assertGreaterEqual(
            a["cycles"] - a["overhead"], rt.apply("oracle", ENGINEERING)["cycles"]
        )
        self.assertEqual(train(rt, 11), train(rt, 11))
