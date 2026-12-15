"""Independent conservation laws across every legal Discovery II composition."""

import unittest
from collections import Counter
from dataclasses import replace
from simulations.discovery_engine import (
    Genome,
    HW,
    Schedule,
    space,
    simulate,
    scenarios,
)


class EngineTest(unittest.TestCase):
    def test_illegal(self):
        for g in (dict(stream=True), dict(reuse=True), dict(columns=1)):
            with self.assertRaises(ValueError):
                Genome(**g)
        for arg in (
            dict(capacity=1),
            dict(scratch=1),
            dict(backing_width=0),
            dict(lanes=15),
        ):
            with self.assertRaises(ValueError):
                simulate(Genome(), 4, 1, 32, hw=replace(HW, **arg))

    def test_join(self):
        s = Schedule(32, HW)
        slow = s.add([], "slow", "a", cycles=70)
        quick = s.add([], "quick", "b", cycles=3)
        s.add([slow, quick], "join", "c", cycles=1)
        self.assertEqual(s.execute(True)["cycles"], 71)

    def test_grid(self):
        self.assertEqual(len(set(space())), 36)
        for g in space():
            for n, b, w in scenarios():
                x = simulate(g, n, b, w, full=True)
                weights = 5898240 * (1 if g.reuse else b)
                kv = 8192 * n * b
                self.assertEqual(x["backing"], weights + kv + b * 8192)
                wire = (
                    8192 * b
                    + (16384 * b if g.near_kv else kv)
                    + (0 if g.near_weights else weights)
                )
                if g.columns:
                    wire += b * (9 * 10240 + 16384 * (g.near_weights != g.near_kv))
                else:
                    wire += b * (9 * 16384 + 10240)
                self.assertEqual(x["link"], wire)
                self.assertEqual(x["macs"], b * (32 * 128 * 2 * n + 2560 * 4096))
                self.assertTrue(0 < x["utilization"] <= 1 and 0 < x["link_busy"] <= 1)
                self.assertLessEqual(x["scratch_per_owner"], HW.scratch)
                end = Counter()
                traffic = Counter()
                for e in x["events"]:
                    u = e["unit"]
                    self.assertGreaterEqual(e["start"], end[u])
                    self.assertGreater(e["end"], e["start"])
                    end[u] = e["end"]
                    traffic[u.split(".")[0]] += e["bytes"]
                self.assertEqual(max(end.values()), x["cycles"])
                for key in ("local", "control", "link", "backing"):
                    self.assertEqual(traffic[key], x[key])
