import json
import unittest
from simulations.residency import ROOT, account, fixed, STEP, SCRATCH, LIMIT, numerical


class Residency(unittest.TestCase):
    def test_capacity(self):
        base = fixed()
        self.assertEqual(account(4, base)["local_bytes"], 4047936)
        self.assertEqual(account(5, base)["overflow_bytes"], STEP)
        with self.assertRaises(ValueError):
            account(1, base, base + SCRATCH - 1)
        for n in (0, -1, 40961):
            with self.assertRaises(ValueError):
                account(n, base)
        total = 0
        for n in range(1, 513):
            d = account(n, base)
            total += d["external_last_read"] + d["external_last_write"]
            self.assertEqual(total, d["external_cumulative"])
            self.assertLessEqual(d["local_bytes"], LIMIT)

    def test_prefix_and_tail(self):
        # Repeat an earlier position after appending future data.
        results = numerical([1, 4, 5, 129, 1, 5])
        self.assertEqual(results[:1], results[4:5])
        self.assertEqual(results[2], results[5])

    def test_smoke(self):
        self.assertEqual(
            json.loads((ROOT / "online-execution.json").read_text())["trace_sha256"],
            json.loads((ROOT / "reuse/summary.json").read_text())["trace_sha256"],
        )
