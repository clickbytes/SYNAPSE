import unittest
from simulations.rejoin_study import read
from simulations.rejoin_analysis import analyze, numeric, ceilings, accounting
from simulations.rejoin_replay import audit_native
from simulations.rejoin_long import repeated, check_traffic, materialized
from simulations.rejoin_view import OUTPUT, render
from simulations.rejoin_kv import Attention, fast, reserve, CAPACITY, study
from simulations.rejoin_core import machine
import numpy as np


class Evidence(unittest.TestCase):
    def test_long(self):
        self.assertEqual(repeated([9, 1, 1]), dict(first=2, again=3, id=1))
        self.assertIsNone(repeated([8, 2, 7]))
        d = read("long")
        x = numeric(d)
        self.assertEqual(x["values"], 131072)
        self.assertEqual(x["unequal"] + x["misses"] + x["control_misses"], 0)
        d["cases"]["unique"]["rows"][-1]["near"]["traffic"][2] += 1
        with self.assertRaisesRegex(ValueError, "traffic"):
            numeric(d)
        with self.assertRaises(ValueError):
            check_traffic(4, 1, [4, 8192, 32768, 8192, 32768])

    def test_head(self):
        q = np.zeros((32, 128))
        k = np.zeros((3, 8, 128))
        v = np.arange(k.size).reshape(k.shape)
        ref = np.repeat(v.mean(axis=0), 4, axis=0).reshape(1, -1)
        np.testing.assert_allclose(materialized(q, k, v), ref)
        with self.assertRaises(ValueError):
            materialized(q, k[:1], v)

    def test_gate(self):
        r = study()
        self.assertEqual(r, read("kv"))
        self.assertEqual(r["at_least_five_percent"], {"1": 8, "2": 0})
        self.assertFalse(r["passed"])
        self.assertGreater(reserve(8192), CAPACITY)
        with self.assertRaises(ValueError):
            Attention(8192, True, 32, 1, 1)
        with self.assertRaises(ValueError):
            Attention(0, False, 16, 1, 1)
        h = machine(32, 0)
        self.assertEqual(Attention(4096, False, 32, 4, 2).capacity(h), 3835072)
        for n in (4097, 4098, 4099):
            c = fast(n, 32, False, 32, 4, 2)
            v = fast(n, 32, True, 32, 4, 2)
            self.assertEqual(c["read_bytes"], v["read_bytes"])
            self.assertEqual(v["cycles"] - c["cycles"], 536)
            self.assertLess(v["link_bytes"], c["link_bytes"])

    def test_cost(self):
        d = analyze()
        self.assertEqual(d, read("accounting"))
        self.assertTrue(d["passed"])
        self.assertEqual(d["splits"]["test"]["also_qualified"], 14)
        a = accounting((8, 0, 17, 16), "J")
        self.assertEqual(a["backing"], 10227063408 + 10616832)
        self.assertEqual(
            ceilings(dict(cycles=1, backing=1000)), [15, 25, 50, 75, 150, 250]
        )

    def test_trace(self):
        r = read("native")
        audit_native(r)
        r["results"]["J"]["schedule"][0] = "invalid"
        with self.assertRaisesRegex(ValueError, "schedule"):
            audit_native(r)

    def test_shards(self):
        from simulations.rejoin_shards import audit, sizes

        d = read("shards")
        audit(d)
        self.assertEqual(sizes(4099), [1025, 1025, 1025, 1024])
        self.assertEqual(sum(r["unequal"] for r in d["numeric"]), 1)
        self.assertFalse(any(r["errors"][0][0] for r in d["numeric"]))
        d["numeric"][0]["route"][1] += 1
        with self.assertRaisesRegex(ValueError, "owners"):
            audit(d)

    def test_dashboard(self):
        self.assertEqual(render(), OUTPUT.read_text(encoding="utf8"))
