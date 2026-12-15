import unittest

from simulations.fanout import compare, service
from simulations.fanout_control import serialized
from simulations.layer_engine import ENGINEERING
from simulations.receiver_study import charge


class Controls(unittest.TestCase):
    def test_rounds(self):
        for n in (4, 8):
            for b in (True, False):
                for size in (4, 12, 108):
                    packets = [bytes([i + 1]) * size for i in range(1 if b else n)]
                    replay = serialized(n, 4, b, packets)
                    self.assertEqual(
                        service("rounds", n, 4, n, b, size)[:2],
                        (replay["cycles"], replay["byte_hops"]),
                    )

    def test_equal_root(self):
        for n in (4, 8):
            d = compare(n, "root", ENGINEERING)["designs"]
            for bus, pipeline in zip(
                d[f"bus-{n}"]["phases"], d["pipeline"]["phases"], strict=True
            ):
                self.assertEqual(2 * pipeline["width"], bus["width"])
                self.assertEqual(n * bus["width"], 2 * pipeline["installed"])
                self.assertEqual(pipeline["fixed"], bus["fixed"])

    def test_load_charging(self):
        params = dict(pin_ff=1.5, max_ff=10, volts=2)
        data = bytes([0, 255, 255, 0])
        for top, group, expected in (("bus", 4, 32), ("bus", 2, 64), ("tree", 4, 32)):
            row = charge(data, params, 4, top, 1, group)
            self.assertAlmostEqual(row["receiver_pJ"], expected * 1.5 * 4 / 1000)
        self.assertRaises(ValueError, charge, data, params, 4, "tree", 1, 2)

    def test_invalid_width(self):
        self.assertRaises(ValueError, serialized, 4, 4, True, [b"hello"])
