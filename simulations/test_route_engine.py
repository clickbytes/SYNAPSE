import unittest
from simulations.route_engine import keys, route, score
from simulations.route_study import energy
from simulations.layer_engine import ENGINEERING, stack, total


class RouteTests(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(len(set(keys())), 1152)
        with self.assertRaises(ValueError):
            score("11011011001", ENGINEERING[0])

    def test_paths(self):
        self.assertEqual(route(4, "ring", 16, 2, 16, False, False), (18, 160, 0, 0))
        self.assertEqual(route(4, "ring", 16, 2, 16, False, True), (15, 64, 3, 96))
        self.assertEqual(
            route(4, "ring", 16, 2, 16, False, False, (24, 24, 8, 8))[1], 128
        )
        self.assertEqual(route(4, "bus", 16, 2, 16, True, False), (3, 16, 0, 0))
        for t in ("tree", "mesh", "ring", "bus"):
            self.assertEqual(route(8, t, 32, 1, 128, False, True)[2], 7)

    def test_reference(self):
        for k in ("11011011", "11111011", "00000000"):
            c = ENGINEERING[0]
            r = score(k + "000", c, 4)
            self.assertEqual({f: r[f] for f in total(stack(k, c))}, total(stack(k, c)))
            for w, b in energy(r).items():
                self.assertAlmostEqual(
                    b["sole"]["macs"] * r["macs"] / r["cycles"], w * 1000
                )
                self.assertGreaterEqual(b["remaining_pJ"], b["total_pJ"] * 0.49999)
