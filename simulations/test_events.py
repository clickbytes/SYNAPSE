import unittest

from simulations.events import simulate


def row(pc, op, dst, *src):
    return dict(pc=pc, op=op, dst=dst, src=list(src), size=16 if dst >= 0 else 0,
                work=32 if op == "ADD" else 0, bytes=16 if op in ("LOAD", "STORE") else 0)


class EventTests(unittest.TestCase):
    def test_round_trip(self):
        rows = [row(0, "LOAD", 0), row(1, "ADD", 1, 0, 0), row(2, "STORE", -1, 1)]
        result = simulate(rows)
        self.assertEqual(result["cycles"], 14 + 7 + 14)
        self.assertEqual(result["external_bytes"], 64)
        self.assertEqual(result["sram_bytes"], 80)
        self.assertEqual(simulate(rows, lanes=16)["cycles"], 33)

    def test_queue_and_ports(self):
        rows = [row(0, "LOAD", 0), row(1, "LOAD", 1)]
        self.assertEqual(simulate(rows, dma=2, issue=2)["cycles"], 15)
        self.assertEqual(simulate(rows, dma=2, queue=1)["cycles"], 28)
        with self.assertRaises(ValueError):
            simulate(rows, capacity=16, banks=1)
        with self.assertRaises(ValueError):
            simulate([row(0, "ADD", 1, 0)])

    def test_barrier_and_antidependency(self):
        rows = [row(0, "LOAD", 0), row(1, "ADD", 1, 0, 0), row(2, "LOAD", 0),
                row(3, "BARRIER", -1), row(4, "LOAD", 2)]
        trace = simulate(rows, units=2)["events"]
        self.assertEqual(trace[2]["start"], 16)
        self.assertGreaterEqual(trace[4]["start"], trace[3]["end"])
