import json
import unittest
from simulations.memory_check import ROOT, verify, ROUTES


class Placement(unittest.TestCase):
    def test_gate(self):
        data = json.loads((ROOT / "memory-side.json").read_text())
        self.assertEqual(len(data), 63)
        for i in range(0, len(data), 3):
            a, p, b = data[i : i + 3]
            self.assertEqual(tuple(r["route"] for r in (a, p, b)), ROUTES)
            for r in (a, p, b):
                verify(r)
                self.assertEqual(r["link"], r["to_memory"] + r["to_processor"])
                with self.assertRaises(ValueError):
                    verify(dict(r, backing_write=r["backing_write"] + 1))
            self.assertEqual(a["backing_read"], b["backing_read"])
            self.assertEqual(b["link"] < a["link"], a["positions"] > 4)
            self.assertEqual(b["link"] < p["link"], a["positions"] > 8)
