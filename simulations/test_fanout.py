import unittest
from simulations.fanout import service, geometry, compare
from simulations.layer_engine import ENGINEERING
from simulations.beat_replay import replay


class FanoutTests(unittest.TestCase):
    def test_domain(self):
        for args in [(3, 4, 1), (4, 0, 1), (4, 4, 5), (8, True, 4), (8, 4, 0)]:
            with self.assertRaises(ValueError):
                service("bus", *args, True, 16)
        with self.assertRaises(ValueError):
            service("pipeline", 4, 4, 2, True, 16)
        with self.assertRaises(ValueError):
            service("other", 4, 4, 4, True, 16)
        self.assertEqual(geometry(4), ((3, 1), 6))
        self.assertEqual(geometry(8), ((5, 3, 1), 16))

    def test_beat_paths(self):
        for n in (4, 8):
            for b in (True, False):
                for beats in (1, 2, 3, 17):
                    for mode in ("pipeline", "bus"):
                        for g in [n] if mode == "pipeline" else range(1, n + 1):
                            size = beats * 4
                            data = [bytes([i + 1]) * size for i in range(1 if b else n)]
                            res = replay(
                                "tree" if mode == "pipeline" else mode, n, 4, g, b, data
                            )
                            cycles, hops, _, reserve = service(mode, n, 4, g, b, size)
                            self.assertEqual(
                                (cycles, hops), (res["cycles"], res["byte_hops"])
                            )
                            self.assertLessEqual(res["peak_buffer"], n * reserve)

    def test_bus_grants(self):
        self.assertEqual(service("bus", 8, 32, 3, True, 64), (12, 192, 6, 0))
        self.assertEqual(service("bus", 8, 32, 8, False, 64), (32, 512, 16, 0))

    def test_earlier_break_even(self):
        c = compare(4, "aggregate", ENGINEERING)
        for k, r in c["designs"].items():
            for case, row in zip(ENGINEERING, r["phases"]):
                self.assertEqual(row["installed"], case[4])
            self.assertEqual(
                r["total"]["cycles"], sum(p["cycles"] for p in r["phases"])
            )
        for mode, limits in c["bounds"].items():
            cap = limits["first_strict_bus_capacity"]
            for g in range(1, 5):
                self.assertEqual(
                    c["designs"][f"bus-{g}"]["total"]["cycles"]
                    < c["designs"][mode]["total"]["cycles"],
                    cap is not None and g >= cap,
                )
