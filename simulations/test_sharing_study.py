import unittest
from simulations.sharing_tiles import Machine, events, duration, tile
from simulations.sharing_service import account, storage, validate
from simulations.sharing_private import expected, compare, PCS, STEPS
from simulations.sharing_study import compare as study
import numpy as np


class Sharing(unittest.TestCase):
    def test_capacity(self):
        h = Machine("isolated", 32)
        self.assertEqual(storage(h)["total"], 4206304)
        with self.assertRaisesRegex(ValueError, "capacity"):
            account(h, (0,))
        self.assertEqual(validate(Machine("isolated", 32, capacity=4206304)), 8)
        self.assertEqual(storage(Machine("isolated", 32, rows=8))["total"], 3703488)

    def test_bypass(self):
        for bus in (8, 16, 32, 64):
            for p in (0, 1, 2):
                configs = [
                    Machine(m, bus, rows=8) for m in ("isolated", "packed", "decoded")
                ]
                solo = account(configs[0], (p,))
                for h in configs[1:]:
                    self.assertEqual(account(h, (p,)), solo)
                    shared = account(h, (p,) * 4)
                    self.assertEqual(shared["model"], 2490539520 + 4 * 786484)
                    self.assertEqual(shared["macs"], 4 * solo["macs"])
                    self.assertEqual(shared["kv_read"], 4 * solo["kv_read"])
                    self.assertEqual(
                        shared["decoded_bytes"],
                        0 if h.mode == "packed" else 5 * 4 * 4022272000,
                    )

    def test_errors(self):
        h = Machine("isolated", 32, rows=8)
        for group in ((), (0, 0), (-1,), (3,), (False,)):
            with self.assertRaises(ValueError):
                account(h, group)
        with self.assertRaises(ValueError):
            tile(h, 2560, 1441, 1)
        with self.assertRaises(ValueError):
            Machine("decoded", 0)

    def test_events(self):
        for t in (
            dict(dma=3, service=17),
            dict(dma=14, service=14),
            dict(dma=38, service=2),
        ):
            e = list(events(t, 37))
            self.assertEqual(duration(t, 37), e[-1][-1])
            for i, (start, dma, alu, end) in enumerate(e):
                self.assertGreaterEqual(alu, dma)
                if i >= 2:
                    self.assertGreaterEqual(start, e[i - 2][-1])

    def test_native(self):
        rows = [
            [i // PCS, 33, i % PCS, 2, 0, 0, 0, 0, 100, 1, 0]
            for i in range(PCS * STEPS)
        ]
        x = list(expected(rows, [[1, 2, 3], [4, 5, 6]]))
        self.assertEqual(x[-1][8], 0)
        self.assertEqual(x[-1][:2], [5, 6])
        with self.assertRaises(ValueError):
            list(expected(rows[:-1], [[1, 2, 3]]))
        private = {"q": np.zeros((3, 4), "<f4")}
        grouped = {"q": np.zeros((12, 4), "<f4")}
        grouped["q"][5, 1] = -0.0
        self.assertEqual(compare(private, grouped, 1)["q"]["unequal"], [0, 1, 0])

    def test_complete(self):
        d = study()
        self.assertEqual(len(d["cases"]), 432)
        self.assertEqual(len(d["bounds"]), 16)
        self.assertEqual(d["simultaneous"], dict(count=16, wins=11, strict=0))
        for row in d["cases"]:
            self.assertEqual(
                row["totals"]["kv_read"] + row["totals"]["kv_write"], 10616832
            )
            self.assertEqual(row["totals"]["macs"], 48274341888)
