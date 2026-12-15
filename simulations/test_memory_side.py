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

    def test_timing(self):
        from simulations.memory_service import run, simulate

        rows = list(run())
        self.assertEqual(len(rows), 204)
        self.assertEqual(rows, json.loads((ROOT / "service.json").read_text()))
        for n in (1, 4, 5, 16, 1152, 4096):
            for pipelined in (False, True):
                for lanes in (0, 32, 64, 96, 128):
                    events = []
                    duration = simulate(n, 32, 128, lanes, pipelined, events)
                    slots = [0, 0]
                    servers = [0] * 4
                    for slot, size, *times in events:
                        self.assertGreaterEqual(times[0], slots[slot])
                        self.assertEqual(times, sorted(times))
                        for i in range(4):
                            self.assertGreaterEqual(times[2 * i], servers[i])
                            servers[i] = times[2 * i + 1]
                        slots[slot] = times[-1]
                    self.assertGreater(duration, max(slots))
                    self.assertEqual(sum(r[1] for r in events), 8192 * n)
